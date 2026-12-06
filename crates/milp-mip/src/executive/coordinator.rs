//! Epoch-synchronized parallel branch-and-cut coordinator ([`EpochCoordinator`]).
//!
//! Coordinates one lexicographic level from initial presolve, root LP, root cuts, and parallel
//! root heuristics through deterministic epoch barriers until optimality, infeasibility,
//! unboundedness, or a clean [`executive::StopReason`] (`WorkLimit`, `MemoryLimit`, `Cancelled`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use milp_core::certificate::proof;
use milp_core::model::{column, level, problem};
use milp_core::space::{acceptor, hold as hold_alias, lazy, node as space_node, point};
use milp_core::{clock, domain, exec, invariant, raw, row_origin, scale};
use milp_cuts::{cut, round};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver as lp_solver};
use milp_presolve::{outcome as presolve_outcome, postsolve, primal, scheduler as presolve_sched};
use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use crate::config::types;
use crate::executive::{epoch, pure_lp, restart};
use crate::heur::{diving, manager, submip};
use crate::search::{branch, node_store, state};
use crate::{candidate, config, executive, telemetry};

#[cfg(feature = "vipr")]
use crate::vipr::{self, dag};

/// Immutable inputs for solving a single lexicographic objective level.
#[non_exhaustive]
pub struct CoordinatorSpec {
    /// Unreduced level problem (with any earlier-level holds already lowered into rows/bounds).
    pub original_problem: Arc<problem::MipProblem>,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Active held limits from earlier levels.
    pub held_limits: Vec<hold_alias::Hold>,
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map between `original_problem` and `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
    /// Validated solver configuration.
    pub cfg: Arc<config::EngineConfig>,
    /// Execution backend policy.
    pub execution: exec::Execution,
    /// Unique solve identifier for [`exec::ThreadPool`] isolation.
    pub solve_id: exec::SolveId,
    /// Optional warm-start basis snapshot from an earlier level.
    pub initial_basis: Option<basis::BasisSnapshot>,
    /// Optional warm-start crossover snapshot from an earlier level.
    pub initial_crossover: Option<basis::CrossoverSnapshot>,
}

impl CoordinatorSpec {
    /// Creates a [`CoordinatorSpec`] from a [`executive::SolveRequest`], `cfg`, `execution`, and `solve_id`.
    #[must_use]
    pub fn from_request(
        req: &executive::SolveRequest<'_>,
        cfg: Arc<config::EngineConfig>,
        execution: exec::Execution,
        solve_id: exec::SolveId,
    ) -> Self {
        Self {
            original_problem: Arc::clone(&req.problem),
            active_level: req.active_level,
            held_limits: req.held_limits.clone(),
            raw_model: req.raw_model.clone(),
            rescale: req.rescale.clone(),
            cfg,
            execution,
            solve_id,
            initial_basis: req.initial_basis.clone(),
            initial_crossover: req.initial_crossover,
        }
    }
}

/// Optional runtime handles passed into [`EpochCoordinator`].
#[non_exhaustive]
#[derive(Default)]
pub struct CoordinatorRuntime<'a> {
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> CoordinatorRuntime<'a> {
    /// Creates a runtime handle with optional `cancel`.
    #[must_use]
    pub const fn new(cancel: Option<&'a clock::CancelToken>) -> Self {
        Self { cancel }
    }
}

struct CoordinatorState {
    ctx: Arc<state::LevelContext>,
    shared: state::SharedState,
    slots: Vec<Arc<Mutex<epoch::WorkerSlot>>>,
    effective_execution: exec::Execution,
    heur_mgr: manager::HeuristicManager,
    dive_bandit: diving::DiveBanditLedger,
    root_primals: Option<Vec<f64>>,
    root_basis: Option<basis::BasisSnapshot>,
    root_crossover: Option<basis::CrossoverSnapshot>,
    paused_nodes: BTreeMap<clock::WorkerId, node_store::NodeRecord>,
    pending_sb: Option<epoch::PendingStrongBranch>,
    verified_ray: Option<proof::Ray>,
    unbounded_relaxation: bool,
    generation: u16,
    restarts_done: u16,
    last_restart_nodes: u64,
    next_heur_idx: usize,
    #[cfg(feature = "vipr")]
    vipr_recorder: Option<vipr::ViprRecorder>,
    #[cfg(feature = "vipr")]
    root_vipr_claim: Option<dag::ProvedClaim>,
}

/// Deterministic epoch-synchronized single-level branch-and-cut coordinator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpochCoordinator;

impl EpochCoordinator {
    /// Creates an [`EpochCoordinator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Solves the single lexicographic level described by `spec` under `runtime`.
    pub fn solve_level(
        &self,
        spec: CoordinatorSpec,
        runtime: CoordinatorRuntime<'_>,
    ) -> Result<executive::LevelResult, executive::ExecutiveError> {
        if spec
            .original_problem
            .objectives()
            .level(spec.active_level)
            .is_none()
        {
            return Err(executive::ExecutiveError::InvalidLevel(spec.active_level));
        }

        if let Some(cancel_tok) = runtime.cancel
            && cancel_tok.is_cancelled()
        {
            let tel = telemetry::SearchTelemetry::new(
                spec.cfg.work.family_weights(),
                spec.cfg.heur.lp_floor,
            );
            return Ok(executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::Cancelled,
                tel,
            ));
        }

        // Fast pure-LP dispatch when zero integers, single objective level, no indicators, no lazy families.
        if pure_lp::is_pure_lp(&spec.original_problem, &spec.cfg) {
            let mut req =
                executive::SolveRequest::new(Arc::clone(&spec.original_problem), spec.active_level)
                    .with_held(spec.held_limits.clone())
                    .with_cancel(runtime.cancel);
            if let (Some(rm), Some(rs)) = (&spec.raw_model, &spec.rescale) {
                req = req.with_raw(Arc::clone(rm), Arc::clone(rs));
            }
            req.initial_basis = spec.initial_basis.clone();
            req.initial_crossover = spec.initial_crossover;
            return pure_lp::solve_pure_lp(&req, &spec.cfg);
        }

        #[cfg(feature = "vipr")]
        let vipr_recorder = if spec.cfg.certified.is_on() {
            Some(vipr::ViprRecorder::new(
                &spec.original_problem,
                spec.active_level,
                &spec.cfg,
                &spec.execution,
                spec.rescale.as_deref(),
            )?)
        } else {
            None
        };

        let effective_execution = select_effective_execution(&spec);

        // Step 0: Initial presolve.
        let mut init_clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, spec.cfg.work.family_weights());
        let (reduced_problem, postsolve_map, structure_store, presolve_infeasible) =
            run_initial_presolve(&spec, &mut init_clock, runtime.cancel)?;
        let presolve_raw = init_clock.spent_raw();

        if presolve_infeasible {
            let mut tel = telemetry::SearchTelemetry::new(
                spec.cfg.work.family_weights(),
                spec.cfg.heur.lp_floor,
            );
            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
            d.record_phase(telemetry::Phase::Presolve, presolve_raw);
            d.clock_delta = Some(init_clock.take_delta());
            tel.commit_barrier_epoch([d], None, None);
            return Ok(executive::LevelResult::new(
                executive::LevelVerdict::Infeasible,
                executive::StopReason::Completed,
                tel,
            ));
        }

        let mut ctx = state::LevelContext::new(
            reduced_problem,
            Arc::clone(&spec.original_problem),
            postsolve_map,
            &structure_store,
            spec.active_level,
            spec.held_limits.clone(),
        );
        if let (Some(rm), Some(rs)) = (&spec.raw_model, &spec.rescale) {
            ctx = ctx.with_raw(Arc::clone(rm), Arc::clone(rs));
        }
        let ctx_arc = Arc::new(ctx);

        let num_workers = effective_execution.workers().as_usize();
        let mut shared = state::SharedState::new(ctx_arc.problem.columns().len(), &spec.cfg);
        if presolve_raw > 0 {
            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
            d.record_phase(telemetry::Phase::Presolve, presolve_raw);
            d.clock_delta = Some(init_clock.take_delta());
            shared.telemetry.merge_delta(d);
        }

        let slots = build_worker_slots(&ctx_arc, num_workers, 0, &spec.cfg)?;

        let mut coord_state = CoordinatorState {
            ctx: ctx_arc,
            shared,
            slots,
            effective_execution,
            heur_mgr: manager::HeuristicManager::new(),
            dive_bandit: diving::DiveBanditLedger::new(),
            root_primals: None,
            root_basis: None,
            root_crossover: None,
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            verified_ray: None,
            unbounded_relaxation: false,
            generation: 0,
            restarts_done: 0,
            last_restart_nodes: 0,
            next_heur_idx: 0,
            #[cfg(feature = "vipr")]
            vipr_recorder,
            #[cfg(feature = "vipr")]
            root_vipr_claim: None,
        };

        // Step 1: Root LP + root cuts + post-root parallel root heuristics.
        if let Some(early) = self.run_root_stage(&spec, &mut coord_state, &runtime)? {
            return finalize_with_vipr(&spec, &mut coord_state, early);
        }

        // Step 2: Epoch barrier search loop.
        let stop_reason = self.run_epoch_loop(&spec, &mut coord_state, &runtime)?;

        let result = assemble_result(&spec, &mut coord_state, stop_reason);
        finalize_with_vipr(&spec, &mut coord_state, result)
    }

    fn run_root_stage(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &CoordinatorRuntime<'_>,
    ) -> Result<Option<executive::LevelResult>, executive::ExecutiveError> {
        let cancel_atomic = runtime.cancel.map(clock::CancelToken::as_atomic);
        let mut root_node = node_store::NodeRecord::new(
            node_store::NodeId::ROOT,
            number::Rational::from(0),
            0.0,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );

        let root_lp_result = {
            let slot_arc = st.slots.first().ok_or_else(|| {
                executive::ExecutiveError::Invariant(invariant::Error::new(
                    &"executive::root::slot",
                ))
            })?;
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(b) = &spec.initial_basis {
                let _ = slot.state.node_lp.load_basis(b);
            }
            if let Some(c) = &spec.initial_crossover {
                slot.state.node_lp.restore_crossover(c);
            }

            if !spec.cfg.certified.is_on()
                && slot.state.propagate_activity(&st.ctx, 65_536, 0)
                    == milp_lp::propagation::activity::PropagationVerdict::Empty
            {
                let out = slot.state.flush_epoch_output();
                st.shared
                    .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                return Ok(Some(executive::LevelResult::new(
                    executive::LevelVerdict::Infeasible,
                    executive::StopReason::Completed,
                    st.shared.telemetry.clone(),
                )));
            }

            let mut req = lp_node::NodeSolveRequest::default();
            req.pivot_limit = milp_lp::solver::PivotLimit::new(spec.cfg.lp.max_node_pivots.get());
            req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
            let lp_before = slot.state.clock.spent_raw();
            let outcome = {
                let s = &mut slot.state;
                s.node_lp
                    .solve_with_cancel(req, &mut s.clock, cancel_atomic)?
            };
            let lp_spent = slot.state.clock.spent_raw().saturating_sub(lp_before);
            slot.state
                .pending_telemetry
                .record_phase(telemetry::Phase::RootLp, lp_spent);
            slot.state.pending_telemetry.node_lp_raw = slot
                .state
                .pending_telemetry
                .node_lp_raw
                .saturating_add(lp_spent);
            outcome
        };

        match root_lp_result {
            lp_node::NodeOutcome::Infeasible { .. } => {
                #[cfg(feature = "vipr")]
                if let Some(rec) = &mut st.vipr_recorder {
                    record_exact_leaf_vipr(
                        rec,
                        &st.ctx.problem,
                        st.ctx.active_level,
                        node_store::NodeId::ROOT,
                        &[],
                    )?;
                }
                let out = flush_main_slot(&st.slots);
                st.shared
                    .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                return Ok(Some(executive::LevelResult::new(
                    executive::LevelVerdict::Infeasible,
                    executive::StopReason::Completed,
                    st.shared.telemetry.clone(),
                )));
            }
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Cancelled,
                ..
            } => {
                let out = flush_main_slot(&st.slots);
                st.shared
                    .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                return Ok(Some(executive::LevelResult::new(
                    executive::LevelVerdict::Unknown,
                    executive::StopReason::Cancelled,
                    st.shared.telemetry.clone(),
                )));
            }
            lp_node::NodeOutcome::Optimal {
                objective_approx,
                mut safe_bound,
                primals_approx,
                ..
            } => {
                st.root_primals = Some(primals_approx.clone());
                if let Some(ref sb) = safe_bound {
                    st.shared.telemetry.set_root_dual_bound(sb.clone());
                    root_node.lower_bound = sb.clone();
                } else {
                    st.unbounded_relaxation = true;
                    // Check exact LP relaxation for infeasibility or integral recession ray.
                    if let Some(ray_check) = check_root_relaxation_ray(
                        &st.ctx.problem,
                        st.ctx.active_level,
                        cancel_atomic,
                    )? {
                        match ray_check {
                            RootRayCheck::Infeasible => {
                                let out = flush_main_slot(&st.slots);
                                st.shared
                                    .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                                return Ok(Some(executive::LevelResult::new(
                                    executive::LevelVerdict::Infeasible,
                                    executive::StopReason::Completed,
                                    st.shared.telemetry.clone(),
                                )));
                            }
                            RootRayCheck::Ray(ray) => {
                                st.verified_ray = Some(ray);
                            }
                        }
                    }
                }
                root_node.estimate = objective_approx;

                #[cfg(feature = "vipr")]
                if let Some(rec) = &mut st.vipr_recorder
                    && safe_bound.is_some()
                {
                    let claim = record_exact_leaf_vipr(
                        rec,
                        &st.ctx.problem,
                        st.ctx.active_level,
                        node_store::NodeId::ROOT,
                        &[],
                    )?;
                    st.root_vipr_claim = Some(claim);
                }

                // Check if root LP iterate is already integer-feasible, repeating if lazy families
                // separate violated cuts on the integral relaxation point.
                let mut cur_primals = primals_approx.clone();
                let mut root_cands = {
                    let slot_arc = st.slots.first().ok_or_else(|| {
                        executive::ExecutiveError::Invariant(invariant::Error::new(
                            &"executive::root::slot",
                        ))
                    })?;
                    let mut slot = slot_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.root_basis =
                        Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                    st.root_crossover = Some(slot.state.node_lp.crossover_snapshot());
                    slot.state.node_lp.iterate().map(|it| {
                        slot.state.branch_scheduler.collect_candidates(
                            &st.ctx.problem,
                            &it,
                            &slot.state.trail,
                        )
                    })
                };

                for _lazy_round in 0..64_usize {
                    if !root_cands.as_ref().is_some_and(Vec::is_empty) {
                        break;
                    }
                    let int_vals = extract_rounded_integers(&st.ctx.problem, &cur_primals);
                    let mut tmp_clk = clock::WorkClock::new(
                        clock::WorkerId::MAIN,
                        spec.cfg.work.family_weights(),
                    );
                    let shared_snap =
                        make_shared_input(spec, st, Vec::new(), false, runtime.cancel);
                    let (inc_opt, lazy_rows) = epoch::evaluate_candidate_with_lazy(
                        &shared_snap,
                        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                        &mut tmp_clk,
                        cancel_atomic,
                    );
                    if let Some(inc) = inc_opt {
                        if !lazy_rows.is_empty() {
                            for cut_item in
                                epoch::lazy_rows_to_cuts(&lazy_rows, st.ctx.base_validity)
                            {
                                let _ = st.shared.cut_pool.commit_cut(cut_item, None, 0);
                            }
                        }
                        st.shared.offer_incumbent(inc);
                        if st.verified_ray.is_some() {
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            let mut res = executive::LevelResult::new(
                                executive::LevelVerdict::Unbounded,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            );
                            res.incumbent = st.shared.incumbent.clone();
                            res.ray = st.verified_ray.clone();
                            res.basis = st.root_basis.clone();
                            res.crossover = st.root_crossover;
                            return Ok(Some(res));
                        }
                        if safe_bound.is_some() {
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            let mut res = executive::LevelResult::new(
                                executive::LevelVerdict::Optimal,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            );
                            res.incumbent = st.shared.incumbent.clone();
                            res.dual_bound = safe_bound;
                            res.basis = st.root_basis.clone();
                            res.crossover = st.root_crossover;
                            return Ok(Some(res));
                        }
                        break;
                    }
                    if lazy_rows.is_empty() {
                        break;
                    }
                    let new_cuts = epoch::lazy_rows_to_cuts(&lazy_rows, st.ctx.base_validity);
                    if new_cuts.is_empty() {
                        break;
                    }
                    let slot_arc = st.slots.first().ok_or_else(|| {
                        executive::ExecutiveError::Invariant(invariant::Error::new(
                            &"executive::root::slot",
                        ))
                    })?;
                    let mut slot = slot_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    for cut_item in new_cuts {
                        let c_valid = cut_item.validity();
                        let terms = cut_item.terms().to_vec();
                        let upper = cut_item.upper();
                        if let Some(rref) = st.shared.cut_pool.commit_cut(cut_item, None, 0) {
                            let _ = slot.state.node_lp.append_cut(&terms, upper, c_valid, rref);
                            slot.local_cut_refs.insert(rref);
                        }
                    }
                    let mut req = lp_node::NodeSolveRequest::default();
                    req.pivot_limit =
                        milp_lp::solver::PivotLimit::new(spec.cfg.lp.max_node_pivots.get());
                    req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                    let re_out = {
                        let s = &mut slot.state;
                        s.node_lp
                            .solve_with_cancel(req, &mut s.clock, cancel_atomic)?
                    };
                    match re_out {
                        lp_node::NodeOutcome::Infeasible { .. } => {
                            drop(slot);
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            return Ok(Some(executive::LevelResult::new(
                                executive::LevelVerdict::Infeasible,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            )));
                        }
                        lp_node::NodeOutcome::Optimal {
                            safe_bound: next_sb,
                            primals_approx: next_p,
                            objective_approx: next_obj,
                            ..
                        } => {
                            cur_primals = next_p.clone();
                            st.root_primals = Some(next_p);
                            if let Some(sb) = &next_sb {
                                safe_bound = Some(sb.clone());
                                root_node.lower_bound = sb.clone();
                                st.shared.telemetry.set_root_dual_bound(sb.clone());
                            }
                            root_node.estimate = next_obj;
                            st.root_basis =
                                Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                            st.root_crossover = Some(slot.state.node_lp.crossover_snapshot());
                            root_cands = slot.state.node_lp.iterate().map(|it| {
                                slot.state.branch_scheduler.collect_candidates(
                                    &st.ctx.problem,
                                    &it,
                                    &slot.state.trail,
                                )
                            });
                        }
                        _ => {
                            break;
                        }
                    }
                }

                // Root cutting-plane rounds (skipped in certified mode or unbounded relaxation).
                if spec.cfg.cuts.enabled.is_on()
                    && !spec.cfg.certified.is_on()
                    && safe_bound.is_some()
                    && !root_cands.as_ref().is_some_and(Vec::is_empty)
                    && let Some(cut_early) =
                        self.run_root_cuts(spec, st, &mut root_node, cancel_atomic)?
                {
                    return Ok(Some(cut_early));
                }

                // Flush root LP/cut telemetry before root heuristics.
                let root_out = flush_main_slot(&st.slots);
                st.shared
                    .commit_epoch_barrier(vec![root_out], &st.ctx, &spec.cfg);

                // Post-root-LP parallel root heuristics (when non-certified and not yet closed).
                if !spec.cfg.certified.is_on()
                    && !is_gap_closed(st)
                    && !work_limit_reached(spec, st)
                    && !is_cancelled(runtime.cancel)
                {
                    self.run_root_heuristics(spec, st, runtime)?;
                    if st.verified_ray.is_some() && st.shared.incumbent.is_some() {
                        let mut res = executive::LevelResult::new(
                            executive::LevelVerdict::Unbounded,
                            executive::StopReason::Completed,
                            st.shared.telemetry.clone(),
                        );
                        res.incumbent = st.shared.incumbent.clone();
                        res.ray = st.verified_ray.clone();
                        res.basis = st.root_basis.clone();
                        res.crossover = st.root_crossover;
                        return Ok(Some(res));
                    }
                    if is_gap_closed(st) {
                        let mut res = executive::LevelResult::new(
                            executive::LevelVerdict::Optimal,
                            executive::StopReason::Completed,
                            st.shared.telemetry.clone(),
                        );
                        res.incumbent = st.shared.incumbent.clone();
                        res.dual_bound = st.shared.telemetry.dual_bound().cloned();
                        res.basis = st.root_basis.clone();
                        res.crossover = st.root_crossover;
                        return Ok(Some(res));
                    }
                }
            }
            _ => {}
        }

        if let Some(ref sb) = st.shared.telemetry.dual_bound().cloned() {
            root_node.lower_bound = root_node.lower_bound.max(sb.clone());
        }
        root_node.basis = st.root_basis.clone();
        st.shared
            .node_store
            .push_frontier(root_node, &spec.cfg.memory);

        Ok(None)
    }

    fn run_root_cuts(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        root_node: &mut node_store::NodeRecord,
        cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<executive::LevelResult>, executive::ExecutiveError> {
        let max_rounds = spec.cfg.cuts.root_rounds;
        if max_rounds == 0 {
            return Ok(None);
        }
        let cut_settings = spec.cfg.cuts.to_cut_settings();
        let round_driver = round::CutRound::new();

        for _round_idx in 0..max_rounds {
            if is_cancelled_atomic(cancel_atomic) {
                break;
            }
            let work_so_far = st.shared.telemetry.total_raw();
            if let Some(limit) = spec.cfg.work.work_limit
                && work_so_far >= limit
            {
                break;
            }

            let prev_lb = root_node.lower_bound.clone();
            let (round_out, lp_out, cur_primals, cur_basis) = {
                let slot_arc = st.slots.first().ok_or_else(|| {
                    executive::ExecutiveError::Invariant(invariant::Error::new(
                        &"executive::root_cuts::slot",
                    ))
                })?;
                let mut slot = slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let rreq = round::RoundRequest::new(
                    st.ctx.active_level,
                    st.ctx.base_validity,
                    &st.ctx.structure,
                    cut_settings,
                )
                .with_cancel(cancel_atomic);

                let cut_before = slot.state.clock.spent_raw();
                let r_out = {
                    let s = &mut slot.state;
                    round_driver.run(
                        &mut s.node_lp,
                        &mut st.shared.cut_pool,
                        &mut st.shared.cut_scheduler,
                        &mut s.clock,
                        rreq,
                    )?
                };
                let cut_spent = slot.state.clock.spent_raw().saturating_sub(cut_before);
                slot.state
                    .pending_telemetry
                    .record_phase(telemetry::Phase::RootCuts, cut_spent);
                slot.state.pending_telemetry.cuts_generated = slot
                    .state
                    .pending_telemetry
                    .cuts_generated
                    .saturating_add(r_out.stats.total_generated());
                slot.state.pending_telemetry.cuts_applied = slot
                    .state
                    .pending_telemetry
                    .cuts_applied
                    .saturating_add(r_out.stats.total_applied());

                if r_out.applied_refs.is_empty() {
                    (r_out, None, None, None)
                } else {
                    let mut lp_req = lp_node::NodeSolveRequest::default();
                    lp_req.pivot_limit =
                        milp_lp::solver::PivotLimit::new(spec.cfg.lp.max_node_pivots.get());
                    lp_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                    let lp_before = slot.state.clock.spent_raw();
                    let lo = {
                        let s = &mut slot.state;
                        s.node_lp
                            .solve_with_cancel(lp_req, &mut s.clock, cancel_atomic)?
                    };
                    let lp_spent = slot.state.clock.spent_raw().saturating_sub(lp_before);
                    slot.state
                        .pending_telemetry
                        .record_phase(telemetry::Phase::RootLp, lp_spent);
                    let prims = slot.state.node_lp.iterate().map(|it| it.col_values());
                    let bas = Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                    (r_out, Some(lo), prims, bas)
                }
            };

            if round_out.applied_refs.is_empty() {
                break;
            }
            if let Some(prims) = cur_primals {
                st.root_primals = Some(prims);
            }
            if let Some(bas) = cur_basis {
                st.root_basis = Some(bas);
            }
            match lp_out {
                Some(lp_node::NodeOutcome::Infeasible { .. }) => {
                    let out = flush_main_slot(&st.slots);
                    st.shared
                        .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                    return Ok(Some(executive::LevelResult::new(
                        executive::LevelVerdict::Infeasible,
                        executive::StopReason::Completed,
                        st.shared.telemetry.clone(),
                    )));
                }
                Some(lp_node::NodeOutcome::Optimal {
                    safe_bound: Some(sb),
                    objective_approx,
                    primals_approx,
                    ..
                }) => {
                    root_node.lower_bound = root_node.lower_bound.clone().max(sb.clone());
                    root_node.estimate = objective_approx;
                    st.shared.telemetry.update_bounds(Some(sb.clone()), None);
                    if sb <= prev_lb {
                        break;
                    }
                    let all_int = {
                        let slot = st
                            .slots
                            .first()
                            .ok_or_else(|| {
                                executive::ExecutiveError::Invariant(
                                    milp_core::invariant::Error::new(&"executive::root_cuts::slot"),
                                )
                            })?
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        slot.state.node_lp.iterate().is_some_and(|it| {
                            slot.state
                                .branch_scheduler
                                .collect_candidates(&st.ctx.problem, &it, &slot.state.trail)
                                .is_empty()
                        })
                    };
                    if all_int {
                        let int_vals = extract_rounded_integers(&st.ctx.problem, &primals_approx);
                        let mut tmp_clk = clock::WorkClock::new(
                            clock::WorkerId::MAIN,
                            spec.cfg.work.family_weights(),
                        );
                        let shared_snap = make_shared_input(spec, st, Vec::new(), false, None);
                        if let Some(inc) = epoch::evaluate_candidate(
                            &shared_snap,
                            candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                            &mut tmp_clk,
                            cancel_atomic,
                        ) {
                            st.shared.offer_incumbent(inc);
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            let mut res = executive::LevelResult::new(
                                executive::LevelVerdict::Optimal,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            );
                            res.incumbent = st.shared.incumbent.clone();
                            res.dual_bound = Some(sb);
                            res.basis = st.root_basis.clone();
                            return Ok(Some(res));
                        }
                    }
                }
                _ => break,
            }
        }

        Ok(None)
    }

    fn run_root_heuristics(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &CoordinatorRuntime<'_>,
    ) -> Result<(), executive::ExecutiveError> {
        let Some(relaxed) = st.root_primals.clone() else {
            return Ok(());
        };
        let Some(parent_basis) = st.root_basis.clone() else {
            return Ok(());
        };
        if spec.cfg.dive.root_sprint.is_off()
            && spec.cfg.dive.pump_mode == types::PumpMode::Off
            && spec.cfg.dive.rapid.is_off()
        {
            return Ok(());
        }

        let cutoff = st
            .shared
            .incumbent_objective()
            .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));
        let num_workers = st.effective_execution.workers().as_usize();
        let mut tasks = Vec::with_capacity(num_workers);

        let strategies = [
            diving::DiveStrategy::Fractional,
            diving::DiveStrategy::Coefficient,
            diving::DiveStrategy::VectorLength,
            diving::DiveStrategy::Guided,
        ];

        for w in 0..num_workers {
            let role = match w {
                0 => {
                    if spec.cfg.dive.root_sprint.is_on() {
                        epoch::RootHeurRole::Sprint
                    } else if spec.cfg.dive.pump_mode != types::PumpMode::Off {
                        epoch::RootHeurRole::Pump
                    } else {
                        epoch::RootHeurRole::LpFreeWalk
                    }
                }
                1 => {
                    if spec.cfg.dive.pump_mode != types::PumpMode::Off {
                        epoch::RootHeurRole::Pump
                    } else {
                        epoch::RootHeurRole::Dive(diving::DiveStrategy::Coefficient)
                    }
                }
                2 => epoch::RootHeurRole::LpFreeWalk,
                idx => {
                    let strat = strategies
                        .get((idx - 3) % strategies.len())
                        .copied()
                        .unwrap_or(diving::DiveStrategy::Fractional);
                    epoch::RootHeurRole::Dive(strat)
                }
            };
            tasks.push(epoch::EpochTask::RootHeuristic {
                role,
                parent_basis: parent_basis.clone(),
                relaxed: relaxed.clone(),
                cutoff,
            });
        }

        let results = run_epoch_dispatch(spec, st, tasks, false, runtime.cancel)?;
        commit_worker_results(spec, st, results, runtime.cancel)?;

        Ok(())
    }

    fn run_epoch_loop(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &CoordinatorRuntime<'_>,
    ) -> Result<executive::StopReason, executive::ExecutiveError> {
        let num_workers = st.effective_execution.workers().as_usize();

        loop {
            if is_cancelled(runtime.cancel) {
                return Ok(executive::StopReason::Cancelled);
            }
            if st.shared.node_store.is_empty() && st.pending_sb.is_none() {
                return Ok(executive::StopReason::Completed);
            }
            if work_limit_reached(spec, st) {
                return Ok(executive::StopReason::WorkLimit);
            }
            if st.shared.node_store.is_over_hard_limit(&spec.cfg.memory) {
                return Ok(executive::StopReason::MemoryLimit);
            }
            if is_gap_closed(st) && st.pending_sb.is_none() {
                return Ok(executive::StopReason::Completed);
            }
            if st.verified_ray.is_some() && st.shared.incumbent.is_some() {
                return Ok(executive::StopReason::Completed);
            }

            // If a shallow node requested multi-worker parallel strong branching, execute it now.
            if let Some(pending) = st.pending_sb.take() {
                let mut tasks = Vec::with_capacity(num_workers);
                let mut buckets: Vec<Vec<branch::BranchCandidate>> = vec![Vec::new(); num_workers];
                for (idx, cand) in pending.batch.iter().enumerate() {
                    let w_idx = idx % num_workers;
                    if let Some(bucket) = buckets.get_mut(w_idx) {
                        bucket.push(*cand);
                    }
                }
                let cutoff = st
                    .shared
                    .incumbent_objective()
                    .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));
                for bucket in buckets {
                    if bucket.is_empty() {
                        tasks.push(epoch::EpochTask::Idle);
                    } else {
                        tasks.push(epoch::EpochTask::StrongBranchProbe {
                            lineage: pending.node.lineage.clone(),
                            deltas: pending.node.deltas.clone(),
                            parent_basis: pending.parent_basis.clone(),
                            parent_obj: pending.parent_obj,
                            cutoff,
                            budget: pending.budget,
                            candidates: bucket,
                        });
                    }
                }

                let results = run_epoch_dispatch(spec, st, tasks, false, runtime.cancel)?;
                let mut all_probes = Vec::new();
                for res in &results {
                    all_probes.extend(res.probe_results.iter().cloned());
                }
                commit_worker_results(spec, st, results, runtime.cancel)?;

                let choice = {
                    let slot = st
                        .slots
                        .first()
                        .ok_or_else(|| {
                            executive::ExecutiveError::Invariant(milp_core::invariant::Error::new(
                                &"executive::sb::slot",
                            ))
                        })?
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    slot.state.branch_scheduler.reduce_probe_results(
                        &pending.ordered,
                        &all_probes,
                        pending.parent_obj,
                        &mut st.shared.pseudocosts,
                    )
                };
                // Remove the paused StrongBranching task from node_store and spawn children.
                let _ = st.shared.node_store.take_paused(clock::WorkerId::MAIN);
                st.paused_nodes.remove(&clock::WorkerId::MAIN);

                let mut spawned = Vec::new();
                {
                    let mut slot = st
                        .slots
                        .first()
                        .ok_or_else(|| {
                            executive::ExecutiveError::Invariant(milp_core::invariant::Error::new(
                                &"executive::sb::slot",
                            ))
                        })?
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    epoch::spawn_from_choice(
                        choice,
                        epoch::SpawnParent {
                            parent: &pending.node,
                            node_lb: pending.dual_bound,
                            parent_obj: pending.parent_obj,
                            parent_basis: pending.parent_basis,
                        },
                        &st.shared.pseudocosts,
                        &mut slot.state,
                        &mut spawned,
                    );
                    let mut d = slot.state.flush_epoch_output();
                    d.telemetry.nodes_processed = d.telemetry.nodes_processed.saturating_add(1);
                    d.spawned_nodes = spawned;
                    st.shared.commit_epoch_barrier(vec![d], &st.ctx, &spec.cfg);
                }
                continue;
            }

            // Plan normal frontier + paused + sub-MIP tasks across 0..num_workers.
            let allow_shallow_sb = num_workers > 1
                && st.paused_nodes.is_empty()
                && st.shared.node_store.frontier_len() < num_workers;

            let mut tasks = Vec::with_capacity(num_workers);
            for w in 0..num_workers {
                let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                if let Some(paused_rec) = st.paused_nodes.remove(&wid) {
                    let _ = st.shared.node_store.take_paused(wid);
                    let run_cuts = should_run_tree_cuts(spec, st, paused_rec.depth);
                    tasks.push(epoch::EpochTask::ProcessNode {
                        node: paused_rec,
                        resumed: true,
                        run_tree_cuts: run_cuts,
                        tree_heur: None,
                    });
                    continue;
                }

                let has_paused_submip = st.slots.get(w).is_some_and(|s| {
                    s.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .submip_session
                        .is_some()
                });
                if has_paused_submip {
                    tasks.push(epoch::EpochTask::SubMipChunk {
                        spec: epoch::SubMipTaskSpec {
                            kind: submip::SubMipKind::Rins,
                            relaxed: st.root_primals.clone(),
                            incumbent: None,
                            budget_raw: spec.cfg.work.grain.get().saturating_mul(4),
                        },
                        cutoff: None,
                    });
                    continue;
                }

                if let Some(node) = st.shared.node_store.pop_next(&spec.cfg.memory) {
                    let run_cuts = should_run_tree_cuts(spec, st, node.depth);
                    let tree_heur = pick_due_tree_heuristic(spec, st);
                    tasks.push(epoch::EpochTask::ProcessNode {
                        node,
                        resumed: false,
                        run_tree_cuts: run_cuts,
                        tree_heur,
                    });
                } else if !spec.cfg.certified.is_on() && st.shared.incumbent.is_some() && w > 0 {
                    // Idle worker can contribute a chunked RINS/LocalBranching sub-MIP pass.
                    if let Some(submip_task) = maybe_make_submip_task(spec, st) {
                        tasks.push(submip_task);
                    } else {
                        tasks.push(epoch::EpochTask::Idle);
                    }
                } else {
                    tasks.push(epoch::EpochTask::Idle);
                }
            }

            let results = run_epoch_dispatch(spec, st, tasks, allow_shallow_sb, runtime.cancel)?;

            // In certified VIPR single-worker mode, extract exact leaf & branch records.
            #[cfg(feature = "vipr")]
            if st.vipr_recorder.is_some() {
                record_certified_epoch_events(st, &results)?;
            }

            commit_worker_results(spec, st, results, runtime.cancel)?;

            // Check memory limit immediately after committing incumbents at the barrier.
            if st.shared.node_store.is_over_hard_limit(&spec.cfg.memory) {
                return Ok(executive::StopReason::MemoryLimit);
            }

            // Deterministic fixed-coordinate restart re-presolve check at barrier.
            match restart::evaluate_restart(
                &spec.cfg,
                &st.shared,
                &st.ctx,
                st.restarts_done,
                st.last_restart_nodes,
            ) {
                restart::RestartDecision::None => {}
                restart::RestartDecision::Apply(scope) => {
                    let r_out = restart::execute_restart(
                        scope,
                        &spec.cfg,
                        &st.ctx,
                        &mut st.shared,
                        runtime.cancel,
                    );
                    st.restarts_done = st.restarts_done.saturating_add(1);
                    st.last_restart_nodes = st.shared.telemetry.nodes_processed();
                    match r_out {
                        restart::RestartOutcome::ProvenInfeasible { presolve_raw } => {
                            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
                            d.record_phase(telemetry::Phase::RestartLexHandoff, presolve_raw);
                            st.shared.telemetry.merge_delta(d);
                            return Ok(executive::StopReason::Completed);
                        }
                        restart::RestartOutcome::Restarted {
                            new_ctx,
                            presolve_raw,
                        } => {
                            st.ctx = new_ctx;
                            st.generation = st.shared.node_store.generation();
                            if scope == types::RestartScope::RestartRoot {
                                st.paused_nodes.clear();
                                st.pending_sb = None;
                                st.slots = build_worker_slots(
                                    &st.ctx,
                                    num_workers,
                                    st.generation,
                                    &spec.cfg,
                                )?;
                            }
                            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
                            d.record_phase(telemetry::Phase::RestartLexHandoff, presolve_raw);
                            st.shared.telemetry.merge_delta(d);
                        }
                    }
                }
            }
        }
    }
}

fn run_epoch_dispatch(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    tasks: Vec<epoch::EpochTask>,
    allow_shallow_sb: bool,
    cancel: Option<&clock::CancelToken>,
) -> Result<Vec<epoch::EpochWorkerResult>, executive::ExecutiveError> {
    let shared_cuts: Vec<(row_origin::RowRef, cut::Cut)> = st
        .shared
        .cut_pool
        .cuts_valid_at(st.ctx.active_level, None)
        .into_iter()
        .map(|(rref, c)| (rref, c.clone()))
        .collect();

    let mut shared_input = make_shared_input(spec, st, shared_cuts, allow_shallow_sb, cancel);
    shared_input.tasks = tasks;
    let shared_arc = Arc::new(shared_input);

    if st.effective_execution.workers().get() == 1 {
        let res = epoch::execute_worker_task(clock::WorkerId::MAIN, &shared_arc, &st.slots)?;
        return Ok(vec![res]);
    }

    let slots_arc = Arc::new(st.slots.clone());
    let shared_clone = Arc::clone(&shared_arc);
    let slots_clone = Arc::clone(&slots_arc);
    let raw_results = st
        .effective_execution
        .execute_epoch(spec.solve_id, cancel, move |wid| {
            epoch::execute_worker_task(wid, &shared_clone, &slots_clone)
        });

    match raw_results {
        Ok(vec_res) => vec_res.into_iter().collect(),
        Err(exec::ExecError::Cancelled { .. }) => Ok(Vec::new()),
        Err(other) => Err(executive::ExecutiveError::Exec(other)),
    }
}

fn commit_worker_results(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    results: Vec<epoch::EpochWorkerResult>,
    _cancel: Option<&clock::CancelToken>,
) -> Result<(), executive::ExecutiveError> {
    let mut outputs = Vec::with_capacity(results.len());
    let mut heur_deltas = Vec::with_capacity(results.len());
    let mut sb_candidate: Option<epoch::PendingStrongBranch> = None;

    let prev_inc = st.shared.incumbent_objective().cloned();
    let prev_lb = st.shared.telemetry.dual_bound().cloned();

    for res in results {
        if let Some(pnode) = res.paused_node {
            st.paused_nodes.insert(res.output.worker, pnode);
        }
        if let Some(sb) = res.pending_sb
            && sb_candidate.is_none()
        {
            sb_candidate = Some(sb);
        }
        for (strat, elapsed, ok) in res.dive_outcomes {
            st.dive_bandit.record(strat, elapsed, ok);
        }
        heur_deltas.push(res.heur_delta);
        outputs.push(res.output);
    }

    st.pending_sb = sb_candidate;
    st.heur_mgr.merge_deltas(heur_deltas);
    st.shared.commit_epoch_barrier(outputs, &st.ctx, &spec.cfg);

    let new_inc = st.shared.incumbent_objective().cloned();
    let new_lb = st.shared.telemetry.dual_bound().cloned();
    if new_inc != prev_inc {
        st.heur_mgr
            .record_progress(manager::ProgressSignal::IncumbentFound);
    } else if new_lb != prev_lb {
        st.heur_mgr
            .record_progress(manager::ProgressSignal::DualBoundImproved);
    }

    if st.unbounded_relaxation {
        st.shared.telemetry.update_bounds(None, new_inc);
    }

    Ok(())
}

#[cfg(feature = "vipr")]
fn record_certified_epoch_events(
    st: &mut CoordinatorState,
    results: &[epoch::EpochWorkerResult],
) -> Result<(), executive::ExecutiveError> {
    let Some(rec) = &mut st.vipr_recorder else {
        return Ok(());
    };
    let problem = &st.ctx.problem;
    let active_level = st.ctx.active_level;

    for res in results {
        for child in &res.output.spawned_nodes {
            let _ = child;
        }
        if res.output.spawned_nodes.len() == 2
            && let (Some(c0), Some(c1)) = (
                res.output.spawned_nodes.first(),
                res.output.spawned_nodes.get(1),
            )
            && let Some(parent_id) = res.output.completed_nodes.first().copied()
            && let Some(last_delta) = c0.deltas.last()
        {
            let below = match last_delta.side {
                domain::Side::Upper => last_delta.value,
                domain::Side::Lower => last_delta.value.saturating_sub(1),
            };
            let (down_id, up_id) = match last_delta.side {
                domain::Side::Upper => (c0.id, c1.id),
                domain::Side::Lower => (c1.id, c0.id),
            };
            rec.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;
        } else if res.output.spawned_nodes.len() == 1
            && let Some(c0) = res.output.spawned_nodes.first()
            && let Some(parent_id) = res.output.completed_nodes.first().copied()
            && let Some(last_delta) = c0.deltas.last()
        {
            rec.record_unary_branch(
                parent_id,
                last_delta.column,
                last_delta.side,
                last_delta.value,
                c0.id,
            )?;
        } else if res.output.spawned_nodes.is_empty()
            && res.output.paused_task.is_none()
            && let Some(leaf_id) = res.output.completed_nodes.first().copied()
        {
            let deltas: Vec<node_store::NodeBoundDelta> = Vec::new();
            let _ = deltas;
            let claim = record_exact_leaf_vipr(rec, problem, active_level, leaf_id, &[])?;
            rec.record_leaf(leaf_id, claim)?;
        }
    }

    Ok(())
}

#[cfg(feature = "vipr")]
fn record_exact_leaf_vipr(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: node_store::NodeId,
    extra_deltas: &[node_store::NodeBoundDelta],
) -> Result<dag::ProvedClaim, executive::ExecutiveError> {
    let active_bounds = rec
        .node_bounds(node_id)
        .cloned()
        .ok_or(vipr::ViprError::UnknownReference)?;

    let lvl = problem
        .objectives()
        .level(active_level)
        .ok_or(executive::ExecutiveError::InvalidLevel(active_level))?;
    let obj = problem
        .objectives()
        .objective(lvl.objective())
        .ok_or(executive::ExecutiveError::InvalidLevel(active_level))?;

    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let mut lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let mut hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        if let Some(Some(b)) = active_bounds.lower.get(col_id.slot())
            && let Some(v) = b.value.to_integer().to_i64()
        {
            lo = match lo {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.max(v)),
            };
        }
        if let Some(Some(b)) = active_bounds.upper.get(col_id.slot())
            && let Some(v) = b.value.to_integer().to_i64()
        {
            hi = match hi {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.min(v)),
            };
        }
        for d in extra_deltas {
            if d.column == col_id {
                match d.side {
                    domain::Side::Lower => {
                        lo = match lo {
                            domain::Endpoint::Free => domain::Endpoint::Finite(d.value),
                            domain::Endpoint::Finite(cur) => {
                                domain::Endpoint::Finite(cur.max(d.value))
                            }
                        };
                    }
                    domain::Side::Upper => {
                        hi = match hi {
                            domain::Endpoint::Free => domain::Endpoint::Finite(d.value),
                            domain::Endpoint::Finite(cur) => {
                                domain::Endpoint::Finite(cur.min(d.value))
                            }
                        };
                    }
                }
            }
        }
        vars.push(builder.add_var(lo, hi)?);
    }

    let mut row_map = Vec::with_capacity(problem.rows().len());
    for (row_id, row_def) in problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            continue;
        }
        let r = builder.add_row(terms, row_def.domain_range())?;
        row_map.push((r, row_id));
    }

    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;

    let opts = lp_solver::LpOptions::new()
        .with_presolve(lp_solver::PresolveMode::Off)
        .with_polish(lp_solver::PolishMode::Auto);
    let mut lp = builder.build_with_options(opts)?;
    let lp_out = lp.solve()?;

    match lp_out.verdict() {
        lp_solver::LpVerdict::Infeasible => {
            let farkas = lp_out
                .farkas()
                .ok_or(vipr::ViprError::NonContradictoryFarkas)?;
            let mut mults = Vec::with_capacity(farkas.multipliers().len());
            for (r, m) in farkas.multipliers() {
                if let Some(&(_, pid)) = row_map.get(r.index()) {
                    mults.push((pid, m.clone()));
                }
            }
            let claim = rec
                .dag_mut()
                .derive_farkas_leaf(problem, &active_bounds, &mults)?;
            rec.record_leaf(node_id, claim.clone())?;
            Ok(claim)
        }
        lp_solver::LpVerdict::Optimal => {
            let mut duals = Vec::new();
            if let Some(d_iter) = lp_out.duals() {
                for (r, d) in d_iter {
                    if !d.is_zero()
                        && let Some(&(_, pid)) = row_map.get(r.index())
                    {
                        duals.push((pid, d.clone()));
                    }
                }
            }
            let claim = rec
                .dag_mut()
                .derive_dual_bound_leaf(problem, &active_bounds, &duals)?;
            rec.record_leaf(node_id, claim.clone())?;
            Ok(claim)
        }
        _ => Err(executive::ExecutiveError::Vipr(
            vipr::ViprError::NonContradictoryFarkas,
        )),
    }
}

fn make_shared_input(
    spec: &CoordinatorSpec,
    st: &CoordinatorState,
    shared_cuts: Vec<(row_origin::RowRef, milp_cuts::cut::Cut)>,
    allow_shallow_sb: bool,
    cancel: Option<&clock::CancelToken>,
) -> epoch::EpochSharedInput {
    let inc_vals = st.shared.incumbent.as_ref().map(|inc| {
        st.ctx
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                st.ctx
                    .postsolve
                    .original(cid)
                    .and_then(|orig_c| inc.candidate.values.get(orig_c.slot()))
                    .and_then(number::Rational::as_i128)
                    .map_or(0, |v| {
                        i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
                            .unwrap_or(0)
                    })
            })
            .collect()
    });

    epoch::EpochSharedInput {
        ctx: Arc::clone(&st.ctx),
        cfg: Arc::clone(&spec.cfg),
        telemetry: st.shared.telemetry.clone(),
        pseudocosts: st.shared.pseudocosts.clone(),
        conflict_clauses: st.shared.conflict_clauses.clone(),
        cut_pool: st.shared.cut_pool.clone(),
        cut_scheduler: st.shared.cut_scheduler.clone(),
        global_fixings: st.shared.global_fixings.clone(),
        shared_cuts,
        incumbent_bound: st.shared.incumbent_objective().cloned(),
        incumbent_values: inc_vals,
        root_primals: st.root_primals.clone(),
        committed_mem_bytes: st.shared.node_store.tree_bytes(),
        tasks: Vec::new(),
        allow_shallow_sb,
        cancel: cancel.cloned(),
    }
}

fn assemble_result(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    stop_reason: executive::StopReason,
) -> executive::LevelResult {
    let inc = st.shared.incumbent.clone();
    let dual_bound = if st.unbounded_relaxation {
        None
    } else {
        st.shared
            .node_store
            .global_lower_bound()
            .or_else(|| st.shared.telemetry.dual_bound().cloned())
    };
    let verdict = match stop_reason {
        executive::StopReason::Completed => {
            if st.verified_ray.is_some() && inc.is_some() {
                executive::LevelVerdict::Unbounded
            } else if inc.is_some() {
                executive::LevelVerdict::Optimal
            } else if st.verified_ray.is_some() {
                executive::LevelVerdict::InfeasibleOrUnbounded
            } else {
                executive::LevelVerdict::Infeasible
            }
        }
        executive::StopReason::WorkLimit
        | executive::StopReason::MemoryLimit
        | executive::StopReason::Cancelled => {
            if inc.is_some() {
                executive::LevelVerdict::Feasible
            } else {
                executive::LevelVerdict::Unknown
            }
        }
    };

    let mut res = executive::LevelResult::new(verdict, stop_reason, st.shared.telemetry.clone());
    res.incumbent = inc;
    res.dual_bound = dual_bound;
    res.ray = st.verified_ray.clone();
    res.basis = st.root_basis.clone();
    res.crossover = st.root_crossover;
    let _ = spec;

    res
}

#[cfg(feature = "vipr")]
fn finalize_with_vipr(
    _spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    mut res: executive::LevelResult,
) -> Result<executive::LevelResult, executive::ExecutiveError> {
    if let Some(rec) = &mut st.vipr_recorder {
        if res.stop_reason != executive::StopReason::Completed
            && let Some(ref root_claim) = st.root_vipr_claim
        {
            rec.record_leaf(node_store::NodeId::ROOT, root_claim.clone())?;
        }
        let inc_vals = res
            .incumbent
            .as_ref()
            .map(|i| i.candidate.values.as_slice());
        let inc_obj = res.incumbent.as_ref().map(|i| &i.candidate.active_value);
        let bytes = rec.finish_and_emit(inc_vals, inc_obj)?;
        res.vipr_proof = Some(bytes);
    }

    Ok(res)
}

#[cfg(not(feature = "vipr"))]
fn finalize_with_vipr(
    _spec: &CoordinatorSpec,
    _st: &mut CoordinatorState,
    res: executive::LevelResult,
) -> Result<executive::LevelResult, executive::ExecutiveError> {
    Ok(res)
}

fn select_effective_execution(spec: &CoordinatorSpec) -> exec::Execution {
    if spec.cfg.certified.is_on() || spec.execution.workers().get() == 1 {
        return exec::Execution::Inline;
    }
    let tiny_model = spec.original_problem.columns().len() <= 2
        && spec.original_problem.rows().len() <= 2
        && spec.original_problem.families().is_empty();
    let tiny_budget = spec
        .cfg
        .work
        .work_limit
        .is_some_and(|w| w <= spec.cfg.work.grain.get() / 2);

    if tiny_model || tiny_budget {
        exec::Execution::Inline
    } else {
        spec.execution.clone()
    }
}

fn run_initial_presolve(
    spec: &CoordinatorSpec,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&clock::CancelToken>,
) -> Result<
    (
        Arc<problem::MipProblem>,
        Arc<postsolve::Postsolve>,
        milp_lp::structure::Structure,
        bool,
    ),
    executive::ExecutiveError,
> {
    if spec.cfg.presolve.enabled.is_off() || spec.cfg.certified.is_on() {
        return Ok((
            Arc::clone(&spec.original_problem),
            Arc::new(postsolve::Postsolve::identity()),
            milp_lp::structure::Structure::new(),
            false,
        ));
    }

    let pset = spec.cfg.presolve.to_presolve_settings()?;
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let mut sched = presolve_sched::PresolveScheduler::new(work_clock, cancel_atom);
    let no_hold = primal::NoHold::new();
    let acceptance = if spec.original_problem.families().is_empty() {
        acceptor::Acceptance::Every
    } else {
        acceptor::Acceptance::Refusing
    };
    match primal::Presolve::run_scheduled(
        &spec.original_problem,
        pset,
        &no_hold,
        acceptance,
        &mut sched,
    ) {
        presolve_outcome::Outcome::Infeasible(_) => Ok((
            Arc::clone(&spec.original_problem),
            Arc::new(postsolve::Postsolve::identity()),
            milp_lp::structure::Structure::new(),
            true,
        )),
        presolve_outcome::Outcome::Reduced(reduced) => Ok((
            Arc::clone(reduced.problem()),
            Arc::clone(reduced.postsolve()),
            reduced.structure().clone(),
            false,
        )),
        presolve_outcome::Outcome::Unchanged(_) | presolve_outcome::Outcome::Stopped { .. } | _ => {
            Ok((
                Arc::clone(&spec.original_problem),
                Arc::new(postsolve::Postsolve::identity()),
                milp_lp::structure::Structure::new(),
                false,
            ))
        }
    }
}

fn build_worker_slots(
    ctx: &Arc<state::LevelContext>,
    num_workers: usize,
    generation: u16,
    cfg: &config::EngineConfig,
) -> Result<Vec<Arc<Mutex<epoch::WorkerSlot>>>, executive::ExecutiveError> {
    let mut slots = Vec::with_capacity(num_workers);
    for w in 0..num_workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
        let ws = state::WorkerState::new(ctx, wid, generation, cfg)?;
        slots.push(Arc::new(Mutex::new(epoch::WorkerSlot::new(ws))));
    }

    Ok(slots)
}

fn flush_main_slot(slots: &[Arc<Mutex<epoch::WorkerSlot>>]) -> state::WorkerEpochOutput {
    if let Some(slot_arc) = slots.first() {
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.state.flush_epoch_output()
    } else {
        state::WorkerEpochOutput::new(clock::WorkerId::MAIN)
    }
}

fn should_run_tree_cuts(spec: &CoordinatorSpec, st: &CoordinatorState, depth: u32) -> bool {
    spec.cfg.cuts.enabled.is_on()
        && !spec.cfg.certified.is_on()
        && depth <= spec.cfg.cuts.node_max_depth
        && st.shared.telemetry.nodes_processed() >= spec.cfg.cuts.node_min_processed
}

fn pick_due_tree_heuristic(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
) -> Option<manager::HeuristicId> {
    if spec.cfg.certified.is_on() {
        return None;
    }
    let candidates = [manager::HeuristicId::Rounding, manager::HeuristicId::Diving];
    let has_inc = st.shared.incumbent.is_some();
    for offset in 0..candidates.len() {
        let idx = (st.next_heur_idx + offset) % candidates.len();
        let Some(&hid) = candidates.get(idx) else {
            continue;
        };
        if st
            .heur_mgr
            .is_due(hid, &st.shared.telemetry, has_inc, &spec.cfg.heur)
        {
            st.next_heur_idx = (idx + 1) % candidates.len();
            return Some(hid);
        }
    }

    None
}

fn maybe_make_submip_task(
    spec: &CoordinatorSpec,
    st: &CoordinatorState,
) -> Option<epoch::EpochTask> {
    let has_inc = st.shared.incumbent.is_some();
    let kind = if spec.cfg.heur.rins_enabled.is_on()
        && st.heur_mgr.is_due(
            manager::HeuristicId::Rins,
            &st.shared.telemetry,
            has_inc,
            &spec.cfg.heur,
        ) {
        submip::SubMipKind::Rins
    } else if st.heur_mgr.is_due(
        manager::HeuristicId::LocalBranching,
        &st.shared.telemetry,
        has_inc,
        &spec.cfg.heur,
    ) {
        submip::SubMipKind::LocalBranching
    } else {
        return None;
    };

    let inc_vals = st.shared.incumbent.as_ref().map(|inc| {
        st.ctx
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                st.ctx
                    .postsolve
                    .original(cid)
                    .and_then(|orig_c| inc.candidate.values.get(orig_c.slot()))
                    .and_then(number::Rational::as_i128)
                    .map_or(0, |v| {
                        i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
                            .unwrap_or(0)
                    })
            })
            .collect()
    });
    let hid = match kind {
        submip::SubMipKind::Rins => manager::HeuristicId::Rins,
        _ => manager::HeuristicId::LocalBranching,
    };
    let budget_raw = st.heur_mgr.budget_cap(
        hid,
        &st.shared.telemetry,
        spec.cfg.work.grain.get(),
        &spec.cfg.heur,
    );
    let cutoff = st
        .shared
        .incumbent_objective()
        .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));

    Some(epoch::EpochTask::SubMipChunk {
        spec: epoch::SubMipTaskSpec {
            kind,
            relaxed: st.root_primals.clone(),
            incumbent: inc_vals,
            budget_raw,
        },
        cutoff,
    })
}

fn is_gap_closed(st: &CoordinatorState) -> bool {
    if st.unbounded_relaxation {
        return false;
    }
    let Some(inc) = st.shared.incumbent_objective() else {
        return false;
    };
    let Some(lb) = st
        .shared
        .node_store
        .global_lower_bound()
        .or_else(|| st.shared.telemetry.dual_bound().cloned())
    else {
        return false;
    };
    match st.ctx.cutoff_config.position {
        level::Position::Earlier => lb >= *inc,
        level::Position::Last => {
            lb > *inc || (lb == *inc && st.ctx.problem.tie().entries().is_empty())
        }
    }
}

fn work_limit_reached(spec: &CoordinatorSpec, st: &CoordinatorState) -> bool {
    spec.cfg
        .work
        .work_limit
        .is_some_and(|limit| st.shared.telemetry.total_raw() >= limit)
}

fn is_cancelled(cancel: Option<&clock::CancelToken>) -> bool {
    cancel.is_some_and(clock::CancelToken::is_cancelled)
}

fn is_cancelled_atomic(cancel: Option<&std::sync::atomic::AtomicBool>) -> bool {
    cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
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
                    let r = raw_val.round();
                    if r <= (i64::MIN as f64) {
                        i64::MIN
                    } else if r >= (i64::MAX as f64) {
                        i64::MAX
                    } else {
                        r as i64
                    }
                }
            } else {
                0
            }
        })
        .collect()
}

enum RootRayCheck {
    Infeasible,
    Ray(proof::Ray),
}

fn check_root_relaxation_ray(
    problem: &problem::MipProblem,
    active_level: level::Id,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Option<RootRayCheck>, executive::ExecutiveError> {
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
    let out = lp.solve_with_cancel(100_000, &mut clk, cancel)?;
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
            let ray = proof::Ray::new(entries);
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
