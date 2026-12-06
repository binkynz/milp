//! Epoch-synchronized parallel branch-and-cut coordinator ([`EpochCoordinator`]).
//!
//! Coordinates one lexicographic level from initial presolve, root LP, root cuts, and parallel
//! root heuristics through deterministic epoch barriers until optimality, infeasibility,
//! unboundedness, or a clean [`executive::StopReason`] (`WorkLimit`, `MemoryLimit`, `Cancelled`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::{acceptor, hold as hold_alias, lazy, node as space_node, point, solution};
use milp_core::{clock, domain, exec, invariant, raw, row_origin, scale};
use milp_cuts::{cut, pool, round, scheduler};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver as lp_solver, structure};
use milp_presolve::{outcome as presolve_outcome, postsolve, primal, scheduler as presolve_sched};

use crate::config::types;
use crate::executive::{epoch, pure_lp, restart};
use crate::heur::{diving, lp_free, manager, submip};
use crate::lex::holds;
use crate::search::{branch, conflict, node_store, state};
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
    /// Optional pre-verified initial incumbent for warm-starting search and cutoffs.
    pub initial_incumbent: Option<state::IncumbentState>,
    /// Optional outer lexicographic [`holds::HoldTable`] for `After(k)` validity filtering.
    pub hold_table: Option<holds::HoldTable>,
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
            initial_incumbent: None,
            hold_table: None,
        }
    }

    /// Attaches a pre-verified initial incumbent for warm-starting search and cutoffs.
    #[must_use]
    pub fn with_initial_incumbent(mut self, incumbent: Option<state::IncumbentState>) -> Self {
        self.initial_incumbent = incumbent;
        self
    }

    /// Attaches an outer lexicographic [`holds::HoldTable`] for `After(k)` validity filtering.
    #[must_use]
    pub fn with_hold_table(mut self, hold_table: holds::HoldTable) -> Self {
        self.hold_table = Some(hold_table);
        self
    }
}

/// Optional runtime handles passed into [`EpochCoordinator`].
#[non_exhaustive]
#[derive(Default)]
pub struct CoordinatorRuntime<'c, 'o, 't> {
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'c clock::CancelToken>,
    /// Optional read-only progress observer.
    pub observer: Option<&'o mut (dyn executive::ProgressObserver + 't)>,
    /// Cumulative deterministic work units spent in earlier levels (for progress reporting).
    pub prior_work: u64,
}

impl<'c, 'o, 't> CoordinatorRuntime<'c, 'o, 't> {
    /// Creates a runtime handle with optional `cancel`.
    #[must_use]
    pub const fn new(cancel: Option<&'c clock::CancelToken>) -> Self {
        Self {
            cancel,
            observer: None,
            prior_work: 0,
        }
    }

    /// Attaches a read-only progress observer.
    #[must_use]
    pub fn with_observer<'n, 'nt>(
        self,
        observer: Option<&'n mut (dyn executive::ProgressObserver + 'nt)>,
    ) -> CoordinatorRuntime<'c, 'n, 'nt> {
        CoordinatorRuntime {
            cancel: self.cancel,
            observer,
            prior_work: self.prior_work,
        }
    }

    /// Sets cumulative work units spent in prior lexicographic levels.
    #[must_use]
    pub const fn with_prior_work(mut self, prior_work: u64) -> Self {
        self.prior_work = prior_work;
        self
    }
}

struct SharedArcCache {
    root_primals: Option<Arc<Vec<f64>>>,
    incumbent_rank: Option<solution::Rank>,
    incumbent_values: Option<Arc<Vec<i64>>>,
    global_fixings: Arc<Vec<state::GlobalFixing>>,
    shared_cuts: Arc<Vec<(row_origin::RowRef, cut::Cut)>>,
    cut_pool: Arc<pool::CutPool>,
    conflict_clauses: Arc<conflict::ConflictClauseStore>,
    pseudocosts: Arc<branch::PseudocostTable>,
    cuts_rev: u64,
}

impl SharedArcCache {
    fn new(shared: &state::SharedState) -> Self {
        Self {
            root_primals: None,
            incumbent_rank: None,
            incumbent_values: None,
            global_fixings: Arc::new(shared.global_fixings.clone()),
            shared_cuts: Arc::new(Vec::new()),
            cut_pool: Arc::new(shared.cut_pool.clone()),
            conflict_clauses: Arc::new(shared.conflict_clauses.clone()),
            pseudocosts: Arc::new(shared.pseudocosts.clone()),
            cuts_rev: 1,
        }
    }

    fn refresh_cuts(&mut self, shared: &state::SharedState, active_level: level::Id) {
        let cuts: Vec<(row_origin::RowRef, cut::Cut)> = shared
            .cut_pool
            .cuts_valid_at(active_level, None)
            .into_iter()
            .map(|(rref, c)| (rref, c.clone()))
            .collect();
        self.shared_cuts = Arc::new(cuts);
        self.cut_pool = Arc::new(shared.cut_pool.clone());
        self.cuts_rev = self.cuts_rev.saturating_add(1);
    }

    fn refresh_clauses(&mut self, shared: &state::SharedState) {
        self.conflict_clauses = Arc::new(shared.conflict_clauses.clone());
    }

    fn refresh_pseudocosts(&mut self, shared: &state::SharedState) {
        self.pseudocosts = Arc::new(shared.pseudocosts.clone());
    }

    fn refresh_fixings(&mut self, shared: &state::SharedState) {
        self.global_fixings = Arc::new(shared.global_fixings.clone());
    }

    fn clear_on_root_restart(&mut self, shared: &state::SharedState, active_level: level::Id) {
        self.root_primals = None;
        self.incumbent_rank = None;
        self.incumbent_values = None;
        self.refresh_fixings(shared);
        self.refresh_cuts(shared, active_level);
        self.refresh_clauses(shared);
        self.refresh_pseudocosts(shared);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeferredRootStage {
    Pending,
    Done,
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
    root_reduced_costs: Option<state::SafeReducedCostTable>,
    arc_cache: SharedArcCache,
    paused_nodes: BTreeMap<clock::WorkerId, node_store::NodeRecord>,
    pending_sb: Option<epoch::PendingStrongBranch>,
    verified_ray: Option<certificate::Ray>,
    unbounded_relaxation: bool,
    generation: u16,
    restarts_done: u16,
    last_restart_nodes: u64,
    next_heur_idx: usize,
    deferred_root: DeferredRootStage,
    last_observed_inc: Option<number::Rational>,
    last_observed_bound: Option<number::Rational>,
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
        mut runtime: CoordinatorRuntime<'_, '_, '_>,
    ) -> Result<executive::LevelResult, executive::ExecutiveError> {
        if spec
            .original_problem
            .objectives()
            .level(spec.active_level)
            .is_none()
        {
            return Err(executive::ExecutiveError::InvalidLevel(spec.active_level));
        }

        #[cfg(feature = "vipr")]
        let mut vipr_recorder = if spec.cfg.certified.is_on() {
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

        if let Some(cancel_tok) = runtime.cancel
            && cancel_tok.is_cancelled()
        {
            let tel = telemetry::SearchTelemetry::new(
                spec.cfg.work.family_weights(),
                spec.cfg.heur.lp_floor,
            );
            let res = executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::Cancelled,
                tel,
            );
            #[cfg(feature = "vipr")]
            if let Some(ref mut rec) = vipr_recorder {
                let mut res = res;
                res.vipr_proof = Some(rec.finish_and_emit(None, None)?);
                return Ok(res);
            }
            return Ok(res);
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
            let res = pure_lp::solve_pure_lp(&req, &spec.cfg)?;
            if let Some(obs) = runtime.observer.as_deref_mut() {
                let total_work = runtime.prior_work.saturating_add(res.telemetry.total_raw());
                if let Some(ref inc) = res.incumbent {
                    obs.on_event(&executive::ProgressEvent::Incumbent {
                        level: spec.active_level,
                        objective: inc.candidate.active_value.clone(),
                        work_units: total_work,
                    });
                }
                if let Some(ref bound) = res.dual_bound {
                    obs.on_event(&executive::ProgressEvent::Bound {
                        level: spec.active_level,
                        bound: bound.clone(),
                        work_units: total_work,
                    });
                }
            }
            return Ok(res);
        }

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

        if is_cancelled(runtime.cancel) {
            let mut tel = telemetry::SearchTelemetry::new(
                spec.cfg.work.family_weights(),
                spec.cfg.heur.lp_floor,
            );
            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
            d.record_phase(telemetry::Phase::Presolve, presolve_raw);
            d.clock_delta = Some(init_clock.take_delta());
            tel.commit_barrier_epoch([d], None, None);
            return Ok(executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::Cancelled,
                tel,
            ));
        }
        if spec
            .cfg
            .work
            .work_limit
            .is_some_and(|limit| presolve_raw >= limit)
        {
            let mut tel = telemetry::SearchTelemetry::new(
                spec.cfg.work.family_weights(),
                spec.cfg.heur.lp_floor,
            );
            let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
            d.record_phase(telemetry::Phase::Presolve, presolve_raw);
            d.clock_delta = Some(init_clock.take_delta());
            tel.commit_barrier_epoch([d], None, None);
            return Ok(executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::WorkLimit,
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
        if let Some(ref ht) = spec.hold_table {
            ctx = ctx.with_holds(&structure_store, ht);
        }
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

        let arc_cache = SharedArcCache::new(&shared);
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
            root_reduced_costs: None,
            arc_cache,
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            verified_ray: None,
            unbounded_relaxation: false,
            generation: 0,
            restarts_done: 0,
            last_restart_nodes: 0,
            next_heur_idx: 0,
            deferred_root: DeferredRootStage::Pending,
            last_observed_inc: None,
            last_observed_bound: None,
            #[cfg(feature = "vipr")]
            vipr_recorder,
            #[cfg(feature = "vipr")]
            root_vipr_claim: None,
        };

        if let Some(ref inc) = spec.initial_incumbent {
            coord_state.shared.offer_incumbent(inc.clone());
            refresh_after_incumbent(&spec, &mut coord_state);
            emit_progress(&spec, &mut coord_state, &mut runtime);
        }

        // Step 1: Root LP + root cuts + post-root parallel root heuristics.
        if let Some(early) = self.run_root_stage(&spec, &mut coord_state, &mut runtime)? {
            return finalize_with_vipr(&spec, &mut coord_state, early);
        }

        // Step 2: Epoch barrier search loop.
        let stop_reason = self.run_epoch_loop(&spec, &mut coord_state, &mut runtime)?;

        let result = assemble_result(&spec, &mut coord_state, stop_reason);
        finalize_with_vipr(&spec, &mut coord_state, result)
    }

    fn run_root_stage(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &mut CoordinatorRuntime<'_, '_, '_>,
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

        let pre_lp_inc = if !spec.cfg.certified.is_on()
            && !is_cancelled_atomic(cancel_atomic)
            && !work_limit_reached(spec, st)
            && is_large_mip(&st.ctx.problem)
            && (spec.cfg.dive.rapid.is_on() || spec.cfg.dive.lp_jump.is_on())
        {
            self.run_pre_lp_first_point(spec, st, cancel_atomic)?
        } else {
            None
        };
        if let Some(inc) = pre_lp_inc {
            st.shared.offer_incumbent(inc);
            refresh_after_incumbent(spec, st);
        }
        if work_limit_reached(spec, st) {
            return Ok(None);
        }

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
                    == propagation::activity::PropagationVerdict::Empty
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

            const ROOT_LP_CHUNK_PIVOTS: u32 = 256;
            let lp_cutoff = st
                .shared
                .incumbent_objective()
                .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));
            let lp_before = slot.state.clock.spent_raw();
            let mut pivots_rem = spec.cfg.lp.max_node_pivots.get();
            let mut outcome = loop {
                let step_pivots = pivots_rem.min(ROOT_LP_CHUNK_PIVOTS);
                let mut req = lp_node::NodeSolveRequest::default();
                req.pivot_limit = lp_solver::PivotLimit::new(step_pivots);
                req.cutoff = lp_cutoff;
                req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                    req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
                }
                let step_out = {
                    let s = &mut slot.state;
                    s.node_lp
                        .solve_with_cancel(req, &mut s.clock, cancel_atomic)?
                };
                pivots_rem = pivots_rem.saturating_sub(step_pivots);
                let spent_total = st
                    .shared
                    .telemetry
                    .total_raw()
                    .saturating_add(slot.state.clock.unflushed_raw());
                let stop_now = pivots_rem == 0
                    || is_cancelled_atomic(cancel_atomic)
                    || spec.cfg.work.work_limit.is_some_and(|l| spent_total >= l);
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
            let _ = &mut outcome;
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
                    let _ = vipr::derive_exact_leaf_into_dag(
                        rec,
                        &st.ctx.problem,
                        st.ctx.active_level,
                        node_store::NodeId::ROOT,
                        vipr::CutoffUsage::Disabled,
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
                safe_bound,
                primals_approx,
                reduced_costs,
                ..
            } => {
                let mut tightened_sb = safe_bound
                    .as_ref()
                    .map(|sb| st.ctx.cutoff_config.bound_from_safe(sb));
                set_root_primals(st, Some(primals_approx.clone()));
                if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                    record_root_reduced_costs(spec, st, safe_bound.as_ref(), &reduced_costs);
                }
                if let Some(ref sb) = tightened_sb {
                    st.shared.telemetry.set_root_dual_bound(sb.clone());
                    root_node.lower_bound = sb.clone();
                } else {
                    st.unbounded_relaxation = true;
                    // Check exact LP relaxation in original coordinates for infeasibility or an integral recession ray.
                    let rem_ray = spec.cfg.work.work_limit.map(|lim| {
                        lim.saturating_sub(st.slots.first().and_then(|s| s.lock().ok()).map_or(
                            st.shared.telemetry.total_raw(),
                            |sl| {
                                st.shared
                                    .telemetry
                                    .total_raw()
                                    .saturating_add(sl.state.clock.unflushed_raw())
                            },
                        ))
                    });
                    if let Some(ray_check) = check_root_relaxation_ray(
                        &spec.original_problem,
                        spec.active_level,
                        rem_ray,
                        cancel_atomic,
                    )? {
                        match ray_check {
                            RootRayCheck::Infeasible => {
                                #[cfg(feature = "vipr")]
                                if let Some(rec) = &mut st.vipr_recorder {
                                    let _ = vipr::derive_exact_leaf_into_dag(
                                        rec,
                                        &st.ctx.problem,
                                        st.ctx.active_level,
                                        node_store::NodeId::ROOT,
                                        vipr::CutoffUsage::Disabled,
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
                            RootRayCheck::Ray(ray) => {
                                st.verified_ray = Some(ray);
                            }
                        }
                    }
                }
                root_node.estimate = objective_approx;

                #[cfg(feature = "vipr")]
                if let Some(rec) = &mut st.vipr_recorder
                    && tightened_sb.is_some()
                {
                    let claim = vipr::derive_exact_root_claim_into_dag(
                        rec,
                        &st.ctx.problem,
                        st.ctx.active_level,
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
                    let shared_snap = make_shared_input(spec, st, false, runtime.cancel);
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
                        refresh_after_incumbent(spec, st);
                        if st.verified_ray.is_some() {
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            emit_progress(spec, st, runtime);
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
                        let can_close_root = st.ctx.cutoff_config.position
                            == level::Position::Earlier
                            || st.ctx.problem.tie().entries().is_empty();
                        if tightened_sb.is_some() && can_close_root {
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            emit_progress(spec, st, runtime);
                            let mut res = executive::LevelResult::new(
                                executive::LevelVerdict::Optimal,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            );
                            res.dual_bound =
                                st.shared.incumbent_objective().cloned().or(tightened_sb);
                            res.incumbent = st.shared.incumbent.clone();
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
                        if cut_contradicts_exact_trail(&terms, upper, &slot.state.trail) {
                            drop(slot);
                            st.verified_ray = None;
                            let out = flush_main_slot(&st.slots);
                            st.shared
                                .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                            return Ok(Some(executive::LevelResult::new(
                                executive::LevelVerdict::Infeasible,
                                executive::StopReason::Completed,
                                st.shared.telemetry.clone(),
                            )));
                        }
                        if let Some(rref) = st.shared.cut_pool.commit_cut(cut_item, None, 0) {
                            let _ = slot.state.node_lp.append_cut(&terms, upper, c_valid, rref);
                            slot.local_cut_refs.insert(rref);
                        }
                    }
                    let mut req = lp_node::NodeSolveRequest::default();
                    req.pivot_limit = lp_solver::PivotLimit::new(spec.cfg.lp.max_node_pivots.get());
                    req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                    if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                        req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
                    }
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
                            reduced_costs,
                            ..
                        } => {
                            let next_basis =
                                Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                            let next_xover = Some(slot.state.node_lp.crossover_snapshot());
                            let next_cands = slot.state.node_lp.iterate().map(|it| {
                                slot.state.branch_scheduler.collect_candidates(
                                    &st.ctx.problem,
                                    &it,
                                    &slot.state.trail,
                                )
                            });
                            drop(slot);
                            st.arc_cache.refresh_cuts(&st.shared, st.ctx.active_level);
                            cur_primals = next_p.clone();
                            set_root_primals(st, Some(next_p));
                            if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                                record_root_reduced_costs(
                                    spec,
                                    st,
                                    next_sb.as_ref(),
                                    &reduced_costs,
                                );
                            }
                            if let Some(sb) = &next_sb {
                                let tightened = st.ctx.cutoff_config.bound_from_safe(sb);
                                root_node.lower_bound = tightened.clone();
                                st.shared.telemetry.set_root_dual_bound(tightened.clone());
                                tightened_sb = Some(tightened);
                            }
                            root_node.estimate = next_obj;
                            st.root_basis = next_basis;
                            st.root_crossover = next_xover;
                            root_cands = next_cands;
                        }
                        _ => {
                            break;
                        }
                    }
                }

                // Root cutting-plane rounds (skipped in certified mode or unbounded relaxation).
                if spec.cfg.cuts.enabled.is_on()
                    && !spec.cfg.certified.is_on()
                    && tightened_sb.is_some()
                    && !root_cands.as_ref().is_some_and(Vec::is_empty)
                    && let Some(cut_early) =
                        self.run_root_cuts(spec, st, &mut root_node, cancel_atomic)?
                {
                    return Ok(Some(cut_early));
                }
                st.arc_cache.refresh_cuts(&st.shared, st.ctx.active_level);

                // Push root node into node_store BEFORE flushing barrier and running root
                // heuristics so an empty frontier never latches dual_bound = incumbent.
                if let Some(ref sb) = st.shared.telemetry.dual_bound().cloned() {
                    root_node.lower_bound = sb.clone();
                }
                root_node.basis = st.root_basis.clone();
                st.shared
                    .node_store
                    .push_frontier(root_node, &spec.cfg.memory);

                // Flush root LP/cut telemetry before root heuristics.
                let root_out = flush_main_slot(&st.slots);
                st.shared
                    .commit_epoch_barrier(vec![root_out], &st.ctx, &spec.cfg);
                emit_progress(spec, st, runtime);

                // Post-root-LP parallel root heuristics (when non-certified and not yet closed).
                if !spec.cfg.certified.is_on()
                    && !is_gap_closed(st)
                    && !work_limit_reached(spec, st)
                    && !is_cancelled(runtime.cancel)
                {
                    self.run_root_heuristics(spec, st, runtime)?;
                    emit_progress(spec, st, runtime);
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
                        res.dual_bound = st
                            .shared
                            .incumbent_objective()
                            .cloned()
                            .or_else(|| st.shared.telemetry.dual_bound().cloned());
                        res.incumbent = st.shared.incumbent.clone();
                        res.basis = st.root_basis.clone();
                        res.crossover = st.root_crossover;
                        return Ok(Some(res));
                    }
                }
                return Ok(None);
            }
            lp_node::NodeOutcome::Cutoff { safe_bound, .. } => {
                let lb = st.ctx.cutoff_config.bound_from_safe(&safe_bound);
                st.shared.telemetry.set_root_dual_bound(lb.clone());
                root_node.lower_bound = lb.clone();
                if st.shared.incumbent.is_some() {
                    let out = flush_main_slot(&st.slots);
                    st.shared
                        .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                    emit_progress(spec, st, runtime);
                    let mut res = executive::LevelResult::new(
                        executive::LevelVerdict::Optimal,
                        executive::StopReason::Completed,
                        st.shared.telemetry.clone(),
                    );
                    res.dual_bound = st.shared.incumbent_objective().cloned().or(Some(lb));
                    res.incumbent = st.shared.incumbent.clone();
                    return Ok(Some(res));
                }
            }
            lp_node::NodeOutcome::Unsolved {
                safe_bound: Some(lb),
                ..
            } => {
                let lb = st.ctx.cutoff_config.bound_from_safe(&lb);
                st.shared.telemetry.set_root_dual_bound(lb.clone());
                root_node.lower_bound = lb;
                if let Some(slot_arc) = st.slots.first() {
                    let mut slot = slot_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.root_basis =
                        Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                    st.root_primals = Some(
                        slot.state
                            .node_lp
                            .iterate()
                            .map(|it| it.col_values())
                            .unwrap_or_else(|| vec![0.0; st.ctx.problem.columns().len()]),
                    );
                }
            }
            _ => {
                st.unbounded_relaxation = true;
            }
        }

        if let Some(ref sb) = st.shared.telemetry.dual_bound().cloned() {
            root_node.lower_bound = root_node.lower_bound.max(sb.clone());
        }
        root_node.basis = st.root_basis.clone();
        st.shared
            .node_store
            .push_frontier(root_node, &spec.cfg.memory);

        let root_out = flush_main_slot(&st.slots);
        st.shared
            .commit_epoch_barrier(vec![root_out], &st.ctx, &spec.cfg);
        emit_progress(spec, st, runtime);

        if !st.unbounded_relaxation
            && !spec.cfg.certified.is_on()
            && !is_gap_closed(st)
            && !work_limit_reached(spec, st)
            && !is_cancelled(runtime.cancel)
        {
            self.run_root_heuristics(spec, st, runtime)?;
            emit_progress(spec, st, runtime);
            if is_gap_closed(st) {
                let mut res = executive::LevelResult::new(
                    executive::LevelVerdict::Optimal,
                    executive::StopReason::Completed,
                    st.shared.telemetry.clone(),
                );
                res.dual_bound = st
                    .shared
                    .incumbent_objective()
                    .cloned()
                    .or_else(|| st.shared.telemetry.dual_bound().cloned());
                res.incumbent = st.shared.incumbent.clone();
                res.basis = st.root_basis.clone();
                res.crossover = st.root_crossover;
                return Ok(Some(res));
            }
        }

        Ok(None)
    }

    fn run_pre_lp_first_point(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<state::IncumbentState>, executive::ExecutiveError> {
        let slot_arc = st.slots.first().ok_or_else(|| {
            executive::ExecutiveError::Invariant(invariant::Error::new(&"executive::pre_lp::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bounds: Vec<domain::Bounds> = st
            .ctx
            .problem
            .columns()
            .iter()
            .map(|(_, col)| col.domain_bounds())
            .collect();
        let nnz: u64 = st
            .ctx
            .problem
            .rows()
            .iter()
            .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
            .sum::<u64>()
            .max(1);
        let rem_budget = remaining_single_work(spec, st, slot.state.clock.unflushed_raw());
        if rem_budget == Some(0) {
            drop(slot);
            let pre_out = flush_main_slot(&st.slots);
            st.shared
                .commit_epoch_barrier(vec![pre_out], &st.ctx, &spec.cfg);
            return Ok(None);
        }
        let lock_budget = nnz
            .saturating_mul(6)
            .clamp(32_768, 6_291_456)
            .min(rem_budget.unwrap_or(u64::MAX));
        let (lock_res, lock_spent) = {
            let s = &mut slot.state;
            let mut frame = s.clock.push_frame(lock_budget);
            let res = lp_free::lock_fixing_detailed(
                &st.ctx.problem,
                &st.ctx.structure,
                st.ctx.active_level,
                &bounds,
                &mut frame,
                cancel_atomic,
            );
            let sp = frame.finish();
            (res, sp)
        };
        slot.state
            .pending_telemetry
            .record_phase(telemetry::Phase::RootHeuristics, lock_spent);
        let rem_after_lock = remaining_single_work(spec, st, slot.state.clock.unflushed_raw());
        let (jump_out, spent) = if rem_after_lock == Some(0) {
            (lp_free::LpFreeOutcome::NoPoint, 0_u64)
        } else {
            match lock_res {
                lp_free::LockFixingOutcome::Candidate(cand) => {
                    (lp_free::LpFreeOutcome::Candidate(cand), 0_u64)
                }
                lp_free::LockFixingOutcome::Partial {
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
                                &st.ctx.problem,
                                st.ctx.active_level,
                                &bounds,
                                submip::SubMipKind::Fixing,
                            )
                            .with_fixed_assignments(Some(prefix));
                            let child_budget = nnz
                                .saturating_mul(8)
                                .clamp(65_536, 524_288)
                                .min(rem_after_lock.unwrap_or(u64::MAX));
                            let sub_out = submip::SubMipRunner::new().run_inline(
                                &fspec,
                                &spec.cfg,
                                child_budget,
                                &mut slot.state.clock,
                                cancel_atomic,
                            );
                            let sub_spent = match sub_out {
                                submip::SubMipStepOutcome::Found {
                                    point: pt,
                                    spent_raw,
                                } => {
                                    sub_found =
                                        Some(candidate::CandidatePoint::ReducedIntegral(pt));
                                    spent_raw
                                }
                                submip::SubMipStepOutcome::Yielded { spent_raw }
                                | submip::SubMipStepOutcome::Infeasible { spent_raw }
                                | submip::SubMipStepOutcome::Exhausted { spent_raw }
                                | submip::SubMipStepOutcome::Cancelled { spent_raw } => spent_raw,
                            };
                            slot.state
                                .pending_telemetry
                                .record_heur_lp(telemetry::Phase::SubMip, sub_spent);
                        }
                    }
                    if let Some(cand) = sub_found {
                        (lp_free::LpFreeOutcome::Candidate(cand), 0_u64)
                    } else if remaining_single_work(spec, st, slot.state.clock.unflushed_raw())
                        == Some(0)
                    {
                        (lp_free::LpFreeOutcome::NoPoint, 0_u64)
                    } else {
                        let rem_jump =
                            remaining_single_work(spec, st, slot.state.clock.unflushed_raw());
                        let jump_cfg = lp_free::JumpConfig {
                            idle_limit: nnz.saturating_mul(64).clamp(128_000, 1_048_576),
                            sample: 25,
                            ..lp_free::JumpConfig::default()
                        };
                        let freq = lp_free::JumpRequest::new(
                            &st.ctx.problem,
                            st.ctx.active_level,
                            &bounds,
                            &seed_vals,
                            jump_cfg,
                        )
                        .with_cancel(cancel_atomic);
                        let budget = spec
                            .cfg
                            .work
                            .grain
                            .get()
                            .saturating_mul(64)
                            .max(nnz.saturating_mul(16))
                            .min(2_097_152)
                            .min(rem_jump.unwrap_or(u64::MAX));
                        let s = &mut slot.state;
                        let mut frame = s.clock.push_frame(budget);
                        let out =
                            lp_free::FeasibilityJump::new().run(&freq, &mut s.rng, &mut frame);
                        let sp = frame.finish();
                        (out, sp)
                    }
                }
            }
        };
        slot.state
            .pending_telemetry
            .record_phase(telemetry::Phase::RootHeuristics, spent);
        let mut found = None;
        let rem_eval = remaining_single_work(spec, st, slot.state.clock.unflushed_raw());
        if let lp_free::LpFreeOutcome::Candidate(cand) = jump_out
            && rem_eval != Some(0)
        {
            let shared_snap = make_shared_input(spec, st, false, None);
            let eval_cap = 1_048_576_u64.min(rem_eval.unwrap_or(u64::MAX));
            let mut frame = slot.state.clock.push_frame(eval_cap);
            let piv_lim = lp_solver::PivotLimit::new(8_192);
            (found, _, _) = epoch::evaluate_candidate_with_limit(
                &shared_snap,
                cand,
                Some(piv_lim),
                frame.clock_mut(),
                cancel_atomic,
            );
            let eval_spent = frame.finish();
            slot.state
                .pending_telemetry
                .record_heur_lp(telemetry::Phase::RootHeuristics, eval_spent);
        }
        drop(slot);
        let pre_out = flush_main_slot(&st.slots);
        st.shared
            .commit_epoch_barrier(vec![pre_out], &st.ctx, &spec.cfg);

        Ok(found)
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
        let pending_lp = st
            .slots
            .first()
            .map(|slot_arc| {
                slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .state
                    .pending_telemetry
                    .node_lp_raw
            })
            .unwrap_or(0);
        let root_lp_raw = st.shared.telemetry.node_lp_raw().saturating_add(pending_lp);
        let seeded_lp = root_lp_raw.clamp(spec.cfg.heur.lp_floor, 524_288);
        st.shared
            .cut_scheduler
            .enter_node(scheduler::ContextMode::Root);
        st.shared.cut_scheduler.seed_opening_lp(seeded_lp);
        let root_cut_cap = u64::from(spec.cfg.cuts.work_cap_multiple)
            .saturating_mul(root_lp_raw)
            .max(spec.cfg.cuts.work_cap_floor);
        let mut root_cuts_spent = 0_u64;
        let mut cut_settings = spec.cfg.cuts.to_cut_settings();
        if st.ctx.problem.rows().len() <= 128 {
            cut_settings.families = cut_settings
                .families
                .with(cut::SeparatorSlot::StrongCg)
                .with(cut::SeparatorSlot::Implied);
        } else if st.ctx.problem.columns().len() >= 10_000 && st.ctx.problem.rows().len() <= 2_000 {
            cut_settings.families = cut_settings.families.with(cut::SeparatorSlot::StrongCg);
        }
        let round_driver = round::CutRound::new();

        for _round_idx in 0..max_rounds {
            if is_cancelled_atomic(cancel_atomic) || root_cuts_spent >= root_cut_cap {
                break;
            }
            let prev_lb = root_node.lower_bound.clone();
            let (limit_hit, round_out, lp_out, cur_primals, cur_basis) = {
                let slot_arc = st.slots.first().ok_or_else(|| {
                    executive::ExecutiveError::Invariant(invariant::Error::new(
                        &"executive::root_cuts::slot",
                    ))
                })?;
                let mut slot = slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let live_total = st
                    .shared
                    .telemetry
                    .total_raw()
                    .saturating_add(slot.state.clock.unflushed_raw());
                if spec
                    .cfg
                    .work
                    .work_limit
                    .is_some_and(|limit| live_total >= limit)
                {
                    (true, None, None, None, None)
                } else {
                    let rem_cut = spec
                        .cfg
                        .work
                        .work_limit
                        .map(|lim| lim.saturating_sub(live_total));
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
                        let mut wl_frame = s.clock.push_frame(rem_cut.unwrap_or(u64::MAX / 2));
                        let out = round_driver.run(
                            &mut s.node_lp,
                            &mut st.shared.cut_pool,
                            &mut st.shared.cut_scheduler,
                            wl_frame.clock_mut(),
                            rreq,
                        )?;
                        wl_frame.finish();
                        out
                    };
                    let cut_spent = slot.state.clock.spent_raw().saturating_sub(cut_before);
                    root_cuts_spent = root_cuts_spent.saturating_add(cut_spent);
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
                    for rref in &r_out.applied_refs {
                        if matches!(rref, row_origin::RowRef::Local(_)) {
                            slot.local_cut_refs.insert(*rref);
                        }
                    }

                    let live_after_cut = st
                        .shared
                        .telemetry
                        .total_raw()
                        .saturating_add(slot.state.clock.unflushed_raw());
                    let hit_after = spec
                        .cfg
                        .work
                        .work_limit
                        .is_some_and(|limit| live_after_cut >= limit);
                    if r_out.applied_refs.is_empty() || hit_after {
                        (hit_after, Some(r_out), None, None, None)
                    } else {
                        let mut lp_req = lp_node::NodeSolveRequest::default();
                        lp_req.pivot_limit =
                            lp_solver::PivotLimit::new(spec.cfg.lp.max_node_pivots.get());
                        lp_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                        if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                            lp_req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
                        }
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
                        (false, Some(r_out), Some(lo), prims, bas)
                    }
                }
            };

            if limit_hit || round_out.is_none_or(|r| r.applied_refs.is_empty()) {
                break;
            }
            if let Some(prims) = cur_primals {
                set_root_primals(st, Some(prims));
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
                    reduced_costs,
                    ..
                }) => {
                    if spec.cfg.cuts.root_fixing.is_on() && !spec.cfg.certified.is_on() {
                        record_root_reduced_costs(spec, st, Some(&sb), &reduced_costs);
                    }
                    let sb = st.ctx.cutoff_config.bound_from_safe(&sb);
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
                                executive::ExecutiveError::Invariant(invariant::Error::new(
                                    &"executive::root_cuts::slot",
                                ))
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
                        let shared_snap = make_shared_input(spec, st, false, None);
                        if let Some(inc) = epoch::evaluate_candidate(
                            &shared_snap,
                            candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                            &mut tmp_clk,
                            cancel_atomic,
                        ) {
                            st.shared.offer_incumbent(inc);
                            refresh_after_incumbent(spec, st);
                            if st.ctx.cutoff_config.position == level::Position::Earlier
                                || st.ctx.problem.tie().entries().is_empty()
                            {
                                let out = flush_main_slot(&st.slots);
                                st.shared
                                    .commit_epoch_barrier(vec![out], &st.ctx, &spec.cfg);
                                let mut res = executive::LevelResult::new(
                                    executive::LevelVerdict::Optimal,
                                    executive::StopReason::Completed,
                                    st.shared.telemetry.clone(),
                                );
                                res.dual_bound =
                                    st.shared.incumbent_objective().cloned().or(Some(sb));
                                res.incumbent = st.shared.incumbent.clone();
                                res.basis = st.root_basis.clone();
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

    fn run_root_heuristics(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &CoordinatorRuntime<'_, '_, '_>,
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
            && spec.cfg.dive.period == 0
            && spec.cfg.heur.rins_enabled.is_off()
        {
            return Ok(());
        }

        let cutoff = st
            .shared
            .incumbent_objective()
            .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));
        let num_workers = st.effective_execution.workers().as_usize();
        if num_workers == 1 {
            let had_pre_lp_inc = st.shared.incumbent.is_some();
            let mut single_roles = vec![epoch::RootHeurRole::Rounding];
            if had_pre_lp_inc && spec.cfg.heur.rins_enabled.is_on() {
                single_roles.push(epoch::RootHeurRole::Rens);
            }
            if !had_pre_lp_inc && spec.cfg.dive.rapid.is_on() {
                single_roles.push(epoch::RootHeurRole::LpFreeWalk);
            }
            if !had_pre_lp_inc && spec.cfg.heur.rins_enabled.is_on() {
                single_roles.push(epoch::RootHeurRole::Rens);
            }
            if spec.cfg.dive.period > 0 {
                single_roles.push(epoch::RootHeurRole::Dive(diving::DiveStrategy::Fractional));
                single_roles.push(epoch::RootHeurRole::Dive(diving::DiveStrategy::Coefficient));
                single_roles.push(epoch::RootHeurRole::Dive(
                    diving::DiveStrategy::VectorLength,
                ));
            }
            if !had_pre_lp_inc {
                if spec.cfg.dive.pump_mode != types::PumpMode::Off {
                    single_roles.push(epoch::RootHeurRole::Pump);
                }
                if spec.cfg.dive.root_sprint.is_on() {
                    single_roles.push(epoch::RootHeurRole::Sprint);
                }
                st.deferred_root = DeferredRootStage::Done;
            }
            let pre_inc = if had_pre_lp_inc {
                PreLpIncumbentStatus::Present
            } else {
                PreLpIncumbentStatus::None
            };
            dispatch_single_root_roles(
                spec,
                st,
                &single_roles,
                (&parent_basis, &relaxed, pre_inc),
                runtime.cancel,
            )?;
            return Ok(());
        }

        let mut tasks = Vec::with_capacity(num_workers);

        let strategies = [
            diving::DiveStrategy::Fractional,
            diving::DiveStrategy::Coefficient,
            diving::DiveStrategy::VectorLength,
            diving::DiveStrategy::Guided,
        ];

        for w in 0..num_workers {
            let role = match w {
                0 => epoch::RootHeurRole::Rounding,
                1 => {
                    if spec.cfg.dive.rapid.is_on() {
                        epoch::RootHeurRole::LpFreeWalk
                    } else if spec.cfg.dive.period > 0 {
                        epoch::RootHeurRole::Dive(diving::DiveStrategy::Fractional)
                    } else {
                        epoch::RootHeurRole::Rounding
                    }
                }
                2 => {
                    if spec.cfg.heur.rins_enabled.is_on() {
                        epoch::RootHeurRole::Rens
                    } else if spec.cfg.dive.period > 0 {
                        epoch::RootHeurRole::Dive(diving::DiveStrategy::Coefficient)
                    } else {
                        epoch::RootHeurRole::LpFreeWalk
                    }
                }
                3 => {
                    if spec.cfg.dive.period > 0 {
                        epoch::RootHeurRole::Dive(diving::DiveStrategy::Fractional)
                    } else {
                        epoch::RootHeurRole::LpFreeWalk
                    }
                }
                idx => {
                    let strat = strategies
                        .get((idx - 4) % strategies.len())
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

        let results = run_epoch_dispatch(spec, st, &tasks, false, runtime.cancel)?;
        commit_worker_results(spec, st, results, runtime.cancel)?;

        Ok(())
    }

    fn run_epoch_loop(
        &self,
        spec: &CoordinatorSpec,
        st: &mut CoordinatorState,
        runtime: &mut CoordinatorRuntime<'_, '_, '_>,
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

            if st.deferred_root == DeferredRootStage::Pending
                && st.shared.telemetry.nodes_processed() >= 16
            {
                st.deferred_root = DeferredRootStage::Done;
                if st.shared.incumbent.is_none()
                    && let (Some(relaxed), Some(parent_basis)) =
                        (st.root_primals.clone(), st.root_basis.clone())
                {
                    let mut deferred_roles = Vec::new();
                    if spec.cfg.dive.pump_mode != types::PumpMode::Off {
                        deferred_roles.push(epoch::RootHeurRole::Pump);
                    }
                    if spec.cfg.dive.root_sprint.is_on() {
                        deferred_roles.push(epoch::RootHeurRole::Sprint);
                    }
                    if !deferred_roles.is_empty() {
                        if num_workers == 1 {
                            dispatch_single_root_roles(
                                spec,
                                st,
                                &deferred_roles,
                                (&parent_basis, &relaxed, PreLpIncumbentStatus::None),
                                runtime.cancel,
                            )?;
                        } else {
                            let tasks: Vec<epoch::EpochTask> = (0..num_workers)
                                .map(|w| match deferred_roles.get(w).copied() {
                                    Some(role) => epoch::EpochTask::RootHeuristic {
                                        role,
                                        parent_basis: parent_basis.clone(),
                                        relaxed: relaxed.clone(),
                                        cutoff: None,
                                    },
                                    None => epoch::EpochTask::Idle,
                                })
                                .collect();
                            let results =
                                run_epoch_dispatch(spec, st, &tasks, false, runtime.cancel)?;
                            commit_worker_results(spec, st, results, runtime.cancel)?;
                        }
                        emit_progress(spec, st, runtime);
                        continue;
                    }
                }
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

                let results = run_epoch_dispatch(spec, st, &tasks, false, runtime.cancel)?;
                if is_cancelled(runtime.cancel) {
                    if !results.is_empty() {
                        #[cfg(feature = "vipr")]
                        let prev_inc = st.shared.incumbent_objective().cloned();
                        let pruned_ids = commit_worker_results(spec, st, results, runtime.cancel)?;
                        emit_progress(spec, st, runtime);
                        #[cfg(feature = "vipr")]
                        close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
                        #[cfg(not(feature = "vipr"))]
                        let _ = pruned_ids;
                    }
                    st.pending_sb = Some(pending);
                    return Ok(executive::StopReason::Cancelled);
                }

                let mut all_probes = Vec::new();
                for res in &results {
                    all_probes.extend(res.probe_results.iter().cloned());
                }
                #[cfg(feature = "vipr")]
                let prev_inc = st.shared.incumbent_objective().cloned();
                let sb_probe_pruned = commit_worker_results(spec, st, results, runtime.cancel)?;
                #[cfg(feature = "vipr")]
                close_vipr_pruned_leaves(st, prev_inc.as_ref(), sb_probe_pruned)?;
                #[cfg(not(feature = "vipr"))]
                let _ = sb_probe_pruned;

                let (choice, pruned_cand) = {
                    let slot = st
                        .slots
                        .first()
                        .ok_or_else(|| {
                            executive::ExecutiveError::Invariant(invariant::Error::new(
                                &"executive::sb::slot",
                            ))
                        })?
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    slot.state
                        .branch_scheduler
                        .reduce_probe_results_with_witness(
                            &pending.ordered,
                            &all_probes,
                            pending.parent_obj,
                            &mut st.shared.pseudocosts,
                        )
                };
                #[cfg(not(feature = "vipr"))]
                let _ = pruned_cand;
                // Move the paused StrongBranching task to active before committing children/completion
                // so `published_global_lb` never advances over surviving child lower bounds.
                let _ = st
                    .shared
                    .node_store
                    .resume_paused(pending.worker, pending.node.clone());
                st.paused_nodes.remove(&pending.worker);

                let mut spawned = Vec::new();
                let d = {
                    let mut slot = st
                        .slots
                        .first()
                        .ok_or_else(|| {
                            executive::ExecutiveError::Invariant(invariant::Error::new(
                                &"executive::sb::slot",
                            ))
                        })?
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut choice = epoch::tighten_branch_choice(&st.ctx.cutoff_config, choice);
                    if spec.cfg.certified.is_on()
                        && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
                        && fixes.len() > 1
                        && let Some(&(first_cand, _)) = pending.ordered.first()
                    {
                        choice = Some(branch::BranchChoice::Branch {
                            candidate: first_cand,
                            down_bound: None,
                            up_bound: None,
                        });
                    }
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
                    #[cfg(feature = "vipr")]
                    if let Some(rec) = &mut st.vipr_recorder {
                        record_coordinator_spawn_vipr(
                            rec,
                            &st.ctx,
                            pending.node.id,
                            (&spawned, pruned_cand, &mut slot.state.node_allocator),
                        )?;
                    }
                    let mut d = slot.state.flush_epoch_output();
                    d.telemetry.nodes_processed = d.telemetry.nodes_processed.saturating_add(1);
                    d.spawned_nodes = spawned;
                    d.completed_nodes.push(pending.node.id);
                    d
                };
                #[cfg(feature = "vipr")]
                let prev_inc = st.shared.incumbent_objective().cloned();
                let pruned_ids =
                    st.shared
                        .commit_epoch_barrier_collecting(vec![d], &st.ctx, &spec.cfg);
                clear_pruned_pending_state(st, &pruned_ids);
                #[cfg(feature = "vipr")]
                close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
                #[cfg(not(feature = "vipr"))]
                let _ = pruned_ids;
                continue;
            }

            // Plan normal frontier + paused + sub-MIP tasks across 0..num_workers.
            let allow_shallow_sb = num_workers > 1
                && st.paused_nodes.is_empty()
                && st.shared.node_store.frontier_len() < num_workers;
            let mut sb_assigned = false;

            let mut tasks = Vec::with_capacity(num_workers);
            for w in 0..num_workers {
                let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                if let Some(paused_rec) = st.paused_nodes.remove(&wid) {
                    let _ = st.shared.node_store.resume_paused(wid, paused_rec.clone());
                    let run_cuts = should_run_tree_cuts(spec, st, paused_rec.depth);
                    let give_sb = allow_shallow_sb && !sb_assigned;
                    if give_sb {
                        sb_assigned = true;
                    }
                    tasks.push(epoch::EpochTask::ProcessNode {
                        node: paused_rec,
                        resumed: true,
                        run_tree_cuts: run_cuts,
                        tree_heur: None,
                        allow_shallow_sb: give_sb,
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

                let scheduled_submip = if num_workers == 1
                    && !spec.cfg.certified.is_on()
                    && st.shared.telemetry.epochs() >= 1
                    && st.shared.node_store.frontier_len() > 0
                    && (st.shared.incumbent.is_some() || st.root_primals.is_some())
                {
                    maybe_make_submip_task(spec, st)
                } else {
                    None
                };
                let pop_strategy = if st.shared.incumbent.is_none() {
                    let epoch_idx = st.shared.telemetry.epochs();
                    let work_block =
                        st.shared.telemetry.phase_raw(telemetry::Phase::NodeLp) / 4_194_304;
                    let use_policy = epoch_idx.is_multiple_of(32) || work_block % 6 == 5;
                    if use_policy {
                        node_store::PopStrategy::Policy
                    } else if work_block.is_multiple_of(2) {
                        node_store::PopStrategy::Plunge
                    } else {
                        node_store::PopStrategy::PlungeUp
                    }
                } else if !st.shared.telemetry.epochs().is_multiple_of(2) {
                    node_store::PopStrategy::Plunge
                } else {
                    node_store::PopStrategy::Policy
                };
                if let Some(submip_task) = scheduled_submip {
                    tasks.push(submip_task);
                } else if let Some(node) = st
                    .shared
                    .node_store
                    .pop_next_with(&spec.cfg.memory, pop_strategy)
                {
                    let run_cuts = should_run_tree_cuts(spec, st, node.depth);
                    let tree_heur = pick_due_tree_heuristic(spec, st);
                    let give_sb = allow_shallow_sb && !sb_assigned;
                    if give_sb {
                        sb_assigned = true;
                    }
                    tasks.push(epoch::EpochTask::ProcessNode {
                        node,
                        resumed: false,
                        run_tree_cuts: run_cuts,
                        tree_heur,
                        allow_shallow_sb: give_sb,
                    });
                } else if !spec.cfg.certified.is_on()
                    && (st.shared.incumbent.is_some() || st.root_primals.is_some())
                    && w > 0
                {
                    // Idle worker can contribute a chunked RINS/RENS/LocalBranching/Proximity sub-MIP pass.
                    if let Some(submip_task) = maybe_make_submip_task(spec, st) {
                        tasks.push(submip_task);
                    } else {
                        tasks.push(epoch::EpochTask::Idle);
                    }
                } else {
                    tasks.push(epoch::EpochTask::Idle);
                }
            }

            #[cfg(feature = "vipr")]
            let mut results =
                run_epoch_dispatch(spec, st, &tasks, allow_shallow_sb, runtime.cancel)?;
            #[cfg(not(feature = "vipr"))]
            let results = run_epoch_dispatch(spec, st, &tasks, allow_shallow_sb, runtime.cancel)?;
            if is_cancelled(runtime.cancel) && results.is_empty() {
                for task in tasks {
                    if let epoch::EpochTask::ProcessNode { node, .. } = task {
                        let _ = st
                            .shared
                            .node_store
                            .return_active(node.id, &spec.cfg.memory);
                    }
                }
                return Ok(executive::StopReason::Cancelled);
            }

            // Stitch worker-local VIPR fragments in canonical ascending WorkerId order (0..W).
            #[cfg(feature = "vipr")]
            if let Some(rec) = &mut st.vipr_recorder {
                let fragments: Vec<vipr::stitch::WorkerProofFragment> = results
                    .iter_mut()
                    .filter_map(|r| r.vipr_fragment.take())
                    .collect();
                rec.stitch_fragments(fragments)?;
            }

            #[cfg(feature = "vipr")]
            let prev_inc = st.shared.incumbent_objective().cloned();
            let pruned_ids = commit_worker_results(spec, st, results, runtime.cancel)?;
            emit_progress(spec, st, runtime);
            #[cfg(feature = "vipr")]
            close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
            #[cfg(not(feature = "vipr"))]
            let _ = pruned_ids;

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
                    if scope == types::RestartScope::CleanFrontier {
                        for (wid, rec) in std::mem::take(&mut st.paused_nodes) {
                            let _ = st.shared.node_store.return_paused_to_frontier(
                                wid,
                                rec,
                                &spec.cfg.memory,
                            );
                        }
                        st.pending_sb = None;
                    }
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
                            mut new_ctx,
                            presolve_raw,
                        } => {
                            if let Some(ref ht) = spec.hold_table {
                                let base_struct = new_ctx.structure.clone();
                                new_ctx = Arc::new((*new_ctx).clone().with_holds(&base_struct, ht));
                            }
                            st.ctx = new_ctx;
                            st.generation = st.shared.node_store.generation();
                            if scope == types::RestartScope::RestartRoot {
                                st.paused_nodes.clear();
                                st.pending_sb = None;
                                st.root_primals = None;
                                st.root_basis = None;
                                st.root_crossover = None;
                                st.root_reduced_costs = None;
                                st.arc_cache
                                    .clear_on_root_restart(&st.shared, st.ctx.active_level);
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
    tasks: &[epoch::EpochTask],
    allow_shallow_sb: bool,
    cancel: Option<&clock::CancelToken>,
) -> Result<Vec<epoch::EpochWorkerResult>, executive::ExecutiveError> {
    let mut shared_input = make_shared_input(spec, st, allow_shallow_sb, cancel);
    shared_input.tasks = tasks.to_vec();
    #[cfg(feature = "vipr")]
    if let Some(ref rec) = st.vipr_recorder {
        let task_nodes: Vec<Option<node_store::NodeId>> = tasks
            .iter()
            .map(|t| match t {
                epoch::EpochTask::ProcessNode { node, .. } => Some(node.id),
                _ => None,
            })
            .collect();
        shared_input.vipr_snapshot = Some(Arc::new(rec.snapshot_for_nodes(&task_nodes)?));
    }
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
) -> Result<Vec<node_store::NodeId>, executive::ExecutiveError> {
    let mut outputs = Vec::with_capacity(results.len());
    let mut heur_deltas = Vec::with_capacity(results.len());
    let mut sb_candidate: Option<epoch::PendingStrongBranch> = None;

    let prev_inc = st.shared.incumbent_objective().cloned();
    let prev_lb = st.shared.telemetry.dual_bound().cloned();
    let had_cuts = results.iter().any(|r| !r.output.cuts.is_empty());
    let had_clauses = results.iter().any(|r| !r.output.learned_clauses.is_empty());
    let had_fixings = results.iter().any(|r| !r.output.global_fixings.is_empty());
    let had_pseudocosts = results.iter().any(|r| {
        !r.output.pseudocosts.observations.is_empty()
            || !r.output.pseudocosts.conflict_bumps.is_empty()
            || !r.output.pseudocosts.closures.is_empty()
            || !r.output.pseudocosts.inferences.is_empty()
    });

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
    let pruned_ids = st
        .shared
        .commit_epoch_barrier_collecting(outputs, &st.ctx, &spec.cfg);
    clear_pruned_pending_state(st, &pruned_ids);

    let new_inc = st.shared.incumbent_objective().cloned();
    let new_lb = st.shared.telemetry.dual_bound().cloned();
    if had_cuts {
        st.arc_cache.refresh_cuts(&st.shared, st.ctx.active_level);
    }
    if had_clauses {
        st.arc_cache.refresh_clauses(&st.shared);
    }
    if had_pseudocosts {
        st.arc_cache.refresh_pseudocosts(&st.shared);
    }
    if had_fixings {
        st.arc_cache.refresh_fixings(&st.shared);
    }
    if new_inc != prev_inc {
        st.heur_mgr
            .record_progress(manager::ProgressSignal::IncumbentFound);
        refresh_after_incumbent(spec, st);
    } else if new_lb != prev_lb {
        st.heur_mgr
            .record_progress(manager::ProgressSignal::DualBoundImproved);
    }

    if st.unbounded_relaxation {
        st.shared.telemetry.update_bounds(None, new_inc);
    }

    Ok(pruned_ids)
}

#[cfg(feature = "vipr")]
fn record_coordinator_spawn_vipr(
    rec: &mut vipr::ViprRecorder,
    ctx: &state::LevelContext,
    parent_id: node_store::NodeId,
    (spawned, pruned_cand, allocator): (
        &[node_store::NodeRecord],
        Option<branch::BranchCandidate>,
        &mut node_store::WorkerNodeAllocator,
    ),
) -> Result<(), executive::ExecutiveError> {
    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(last_delta) = c0.deltas.last()
    {
        let below = match last_delta.side {
            domain::Side::Upper => last_delta.value,
            domain::Side::Lower => last_delta
                .value
                .checked_sub(1)
                .ok_or(vipr::ViprError::CapacityOverflow)?,
        };
        let (down_id, up_id) = match last_delta.side {
            domain::Side::Upper => (c0.id, c1.id),
            domain::Side::Lower => (c1.id, c0.id),
        };
        rec.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;
        return Ok(());
    }
    if spawned.len() == 1
        && let Some(c0) = spawned.first()
        && let Some(last_delta) = c0.deltas.last()
    {
        let closed_id = allocator.next_id();
        rec.record_unary_branch(
            parent_id,
            last_delta.column,
            last_delta.side,
            last_delta.value,
            c0.id,
            closed_id,
        )?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problem,
            ctx.active_level,
            closed_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }
    if spawned.is_empty()
        && let Some(cand) = pruned_cand
    {
        let down_id = allocator.next_id();
        let up_id = allocator.next_id();
        rec.record_branch(parent_id, cand.column, cand.below, down_id, up_id)?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problem,
            ctx.active_level,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problem,
            ctx.active_level,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = vipr::derive_exact_leaf_into_dag(
        rec,
        &ctx.problem,
        ctx.active_level,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
}

fn clear_pruned_pending_state(st: &mut CoordinatorState, pruned_ids: &[node_store::NodeId]) {
    if pruned_ids.is_empty() {
        return;
    }
    let pruned_set: BTreeSet<node_store::NodeId> = pruned_ids.iter().copied().collect();
    st.paused_nodes
        .retain(|_, rec| !pruned_set.contains(&rec.id));
    if st
        .pending_sb
        .as_ref()
        .is_some_and(|sb| pruned_set.contains(&sb.node.id))
    {
        st.pending_sb = None;
    }
}

#[cfg(feature = "vipr")]
fn close_vipr_pruned_leaves(
    st: &mut CoordinatorState,
    prev_inc: Option<&number::Rational>,
    pruned_ids: Vec<node_store::NodeId>,
) -> Result<(), executive::ExecutiveError> {
    if let Some(rec) = &mut st.vipr_recorder {
        if let Some(new_inc) = st.shared.incumbent_objective()
            && Some(new_inc) != prev_inc
        {
            let _ = rec.assume_gridded_cutoff(new_inc)?;
        }
        for pid in pruned_ids {
            let _ = vipr::derive_exact_leaf_into_dag(
                rec,
                &st.ctx.problem,
                st.ctx.active_level,
                pid,
                vipr::CutoffUsage::Allowed,
            )?;
        }
    }

    Ok(())
}

fn set_root_primals(st: &mut CoordinatorState, primals: Option<Vec<f64>>) {
    st.arc_cache.root_primals = primals.as_ref().map(|p| Arc::new(p.clone()));
    st.root_primals = primals;
}

fn record_root_reduced_costs(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    safe_bound: Option<&number::Rational>,
    reduced_costs: &[lp_node::SafeReducedCost],
) {
    if spec.cfg.cuts.root_fixing.is_off() || spec.cfg.certified.is_on() {
        return;
    }
    let Some(sb) = safe_bound else {
        return;
    };
    let Some(table) = state::SafeReducedCostTable::from_root_outcome(
        st.ctx.active_level,
        &st.ctx.problem,
        st.ctx.cutoff_config,
        st.ctx.base_validity,
        sb,
        reduced_costs,
        &st.shared.global_fixings,
    ) else {
        return;
    };
    let should_replace = st
        .root_reduced_costs
        .as_ref()
        .is_none_or(|cur| table.raw_lp_lb() >= cur.raw_lp_lb());
    if should_replace {
        st.root_reduced_costs = Some(table);
        apply_root_reduced_cost_fixings(spec, st);
    }
}

fn apply_root_reduced_cost_fixings(spec: &CoordinatorSpec, st: &mut CoordinatorState) {
    if spec.cfg.cuts.root_fixing.is_off() || spec.cfg.certified.is_on() {
        return;
    }
    let Some(inc_obj) = st.shared.incumbent_objective().cloned() else {
        return;
    };
    let Some(table) = st.root_reduced_costs.as_mut() else {
        return;
    };
    let new_fixings = table.derive_fixings(&inc_obj);
    if !new_fixings.is_empty() {
        st.shared.global_fixings.extend(new_fixings);
        st.arc_cache.refresh_fixings(&st.shared);
    }
}

fn refresh_after_incumbent(spec: &CoordinatorSpec, st: &mut CoordinatorState) {
    apply_root_reduced_cost_fixings(spec, st);
    if let Some(inc) = st.shared.incumbent.as_ref() {
        if st.arc_cache.incumbent_rank.as_ref() != Some(&inc.rank) {
            let vals = st
                .ctx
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
                .collect();
            st.arc_cache.incumbent_rank = Some(inc.rank.clone());
            st.arc_cache.incumbent_values = Some(Arc::new(vals));
        }
    } else {
        st.arc_cache.incumbent_rank = None;
        st.arc_cache.incumbent_values = None;
    }
}

fn make_shared_input(
    spec: &CoordinatorSpec,
    st: &CoordinatorState,
    allow_shallow_sb: bool,
    cancel: Option<&clock::CancelToken>,
) -> epoch::EpochSharedInput {
    let dive_strategy = st.dive_bandit.select(
        st.root_primals.is_some(),
        st.shared.telemetry.nodes_processed(),
        st.shared.incumbent.is_some(),
    );

    let single_work_remaining = if st.effective_execution.workers().as_usize() == 1 {
        spec.cfg
            .work
            .work_limit
            .map(|lim| lim.saturating_sub(st.shared.telemetry.total_raw()))
    } else {
        None
    };

    epoch::EpochSharedInput {
        ctx: Arc::clone(&st.ctx),
        cfg: Arc::clone(&spec.cfg),
        telemetry: st.shared.telemetry.clone(),
        pseudocosts: Arc::clone(&st.arc_cache.pseudocosts),
        conflict_clauses: Arc::clone(&st.arc_cache.conflict_clauses),
        cut_pool: Arc::clone(&st.arc_cache.cut_pool),
        cut_scheduler: st.shared.cut_scheduler.clone(),
        heur_mgr: st.heur_mgr.clone(),
        dive_strategy,
        global_fixings: Arc::clone(&st.arc_cache.global_fixings),
        shared_cuts: Arc::clone(&st.arc_cache.shared_cuts),
        cuts_rev: st.arc_cache.cuts_rev,
        incumbent_bound: st.shared.incumbent_objective().cloned(),
        incumbent_values: st.arc_cache.incumbent_values.clone(),
        root_primals: st.arc_cache.root_primals.clone(),
        committed_mem_bytes: st.shared.node_store.tree_bytes(),
        tasks: Vec::new(),
        allow_shallow_sb,
        cancel: cancel.cloned(),
        single_work_remaining,
        #[cfg(feature = "vipr")]
        vipr_snapshot: None,
    }
}

fn assemble_result(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    stop_reason: executive::StopReason,
) -> executive::LevelResult {
    let inc = st.shared.incumbent.clone();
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
    let dual_bound = if verdict == executive::LevelVerdict::Optimal {
        inc.as_ref().map(|i| i.candidate.active_value.clone())
    } else if st.unbounded_relaxation {
        None
    } else {
        st.shared
            .node_store
            .global_lower_bound()
            .or_else(|| st.shared.telemetry.dual_bound().cloned())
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
        let inc_vals = res
            .incumbent
            .as_ref()
            .map(|i| i.candidate.values.as_slice());
        let inc_obj = res.incumbent.as_ref().map(|i| &i.candidate.active_value);

        if !st.unbounded_relaxation {
            let open_leaves = rec.open_leaf_ids();
            if res.stop_reason == executive::StopReason::Completed {
                if open_leaves.as_slice() == [node_store::NodeId::ROOT]
                    && res.verdict != executive::LevelVerdict::Infeasible
                    && let Some(ref root_claim) = st.root_vipr_claim
                {
                    rec.record_leaf(node_store::NodeId::ROOT, root_claim.clone())?;
                } else {
                    if let Some(obj) = inc_obj {
                        let _ = rec.assume_gridded_cutoff(obj)?;
                    }
                    for nid in open_leaves {
                        let _ = vipr::derive_exact_leaf_into_dag(
                            rec,
                            &st.ctx.problem,
                            st.ctx.active_level,
                            nid,
                            vipr::CutoffUsage::Allowed,
                        )?;
                    }
                }
                if !rec.open_leaf_ids().is_empty() {
                    return Err(executive::ExecutiveError::Invariant(invariant::Error::new(
                        &"executive::vipr::open_leaves_on_completed",
                    )));
                }
                let bytes = rec.finish_and_emit(inc_vals, inc_obj)?;
                res.vipr_proof = Some(bytes);
                return Ok(res);
            }

            if res.stop_reason != executive::StopReason::Cancelled
                && !open_leaves.is_empty()
                && open_leaves.len() <= 256
            {
                if let Some(obj) = inc_obj {
                    let _ = rec.assume_gridded_cutoff(obj)?;
                }
                for nid in open_leaves {
                    let _ = vipr::derive_exact_leaf_into_dag(
                        rec,
                        &st.ctx.problem,
                        st.ctx.active_level,
                        nid,
                        vipr::CutoffUsage::Allowed,
                    )?;
                }
            }
            let bytes =
                rec.finish_and_emit_with_fallback(inc_vals, inc_obj, st.root_vipr_claim.as_ref())?;
            res.vipr_proof = Some(bytes);
            return Ok(res);
        }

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
    if spec.execution.workers().get() == 1 {
        return exec::Execution::Inline;
    }
    let tiny_model = spec.original_problem.columns().len() <= 2
        && spec.original_problem.rows().len() <= 2
        && spec.original_problem.families().is_empty();

    if tiny_model {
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
        structure::Structure,
        bool,
    ),
    executive::ExecutiveError,
> {
    if spec.cfg.presolve.enabled.is_off() || spec.cfg.certified.is_on() {
        return Ok((
            Arc::clone(&spec.original_problem),
            Arc::new(postsolve::Postsolve::identity()),
            structure::Structure::new(),
            false,
        ));
    }

    let pset = spec.cfg.presolve.to_presolve_settings()?;
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let mut limit_frame = work_clock.push_frame(spec.cfg.work.work_limit.unwrap_or(u64::MAX / 2));
    let mut sched = presolve_sched::PresolveScheduler::new(limit_frame.clock_mut(), cancel_atom);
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
            structure::Structure::new(),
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
                structure::Structure::new(),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreLpIncumbentStatus {
    None,
    Present,
}

fn dispatch_single_root_roles(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    roles: &[epoch::RootHeurRole],
    (parent_basis, relaxed, pre_inc): (&basis::BasisSnapshot, &[f64], PreLpIncumbentStatus),
    cancel: Option<&clock::CancelToken>,
) -> Result<(), executive::ExecutiveError> {
    let had_pre_lp_inc = pre_inc == PreLpIncumbentStatus::Present;
    let mut post_lp_improved = false;
    let root_heur_start = st
        .shared
        .telemetry
        .phase_raw(telemetry::Phase::RootHeuristics);
    let root_lp_raw = st
        .shared
        .telemetry
        .phase_raw(telemetry::Phase::RootLp)
        .max(spec.cfg.heur.lp_floor);
    let root_heur_cap = root_lp_raw.saturating_mul(8).clamp(4_194_304, 16_777_216);
    for &role in roles {
        if is_gap_closed(st)
            || (!had_pre_lp_inc && st.shared.incumbent.is_some())
            || post_lp_improved
            || work_limit_reached(spec, st)
            || is_cancelled(cancel)
        {
            break;
        }
        let spent_root_heur = st
            .shared
            .telemetry
            .phase_raw(telemetry::Phase::RootHeuristics)
            .saturating_sub(root_heur_start);
        if matches!(
            role,
            epoch::RootHeurRole::Dive(_) | epoch::RootHeurRole::Pump | epoch::RootHeurRole::Sprint
        ) && spent_root_heur >= root_heur_cap
        {
            break;
        }
        let before_obj = st.shared.incumbent_objective().cloned();
        let step_cutoff = st
            .shared
            .incumbent_objective()
            .and_then(|inc| st.ctx.cutoff_config.safe_lp_cutoff(inc));
        let task = epoch::EpochTask::RootHeuristic {
            role,
            parent_basis: parent_basis.clone(),
            relaxed: relaxed.to_vec(),
            cutoff: step_cutoff,
        };
        let results = run_epoch_dispatch(spec, st, &[task], false, cancel)?;
        commit_worker_results(spec, st, results, cancel)?;
        if st.shared.incumbent_objective() != before_obj.as_ref() {
            post_lp_improved = true;
        }
    }

    Ok(())
}

fn is_large_mip(problem: &problem::MipProblem) -> bool {
    if problem.columns().len() >= 1_000 {
        return true;
    }
    let nnz: usize = problem
        .rows()
        .iter()
        .map(|(_, row)| row.terms().len())
        .sum();

    nnz >= 10_000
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
    let tree_heur_raw = st
        .shared
        .telemetry
        .phase_raw(telemetry::Phase::TreeHeuristics);
    let lp_ref = st
        .shared
        .telemetry
        .node_lp_raw()
        .max(spec.cfg.heur.lp_floor);
    let has_inc = st.shared.incumbent.is_some();
    let tight_gap = has_tight_gap(st);
    let max_heur = if tight_gap {
        lp_ref / 16 + 32_768
    } else if has_inc {
        lp_ref / 8 + 65_536
    } else {
        lp_ref / 2 + 131_072
    };
    if tree_heur_raw > max_heur {
        return None;
    }
    let candidates: &[manager::HeuristicId] = if has_inc {
        &[
            manager::HeuristicId::Rounding,
            manager::HeuristicId::Diving,
            manager::HeuristicId::CutoffJump,
            manager::HeuristicId::Breakout,
        ]
    } else if st.shared.telemetry.nodes_processed() <= 64 {
        let nodes = st.shared.telemetry.nodes_processed();
        if spec.cfg.dive.period > 0
            && (nodes <= spec.cfg.dive.early || nodes.is_multiple_of(8))
            && st.heur_mgr.is_due(
                manager::HeuristicId::Diving,
                &st.shared.telemetry,
                has_inc,
                &spec.cfg.heur,
            )
        {
            return Some(manager::HeuristicId::Diving);
        }
        &[
            manager::HeuristicId::Rounding,
            manager::HeuristicId::FeasibilityJump,
            manager::HeuristicId::Diving,
            manager::HeuristicId::Breakout,
            manager::HeuristicId::ShiftPropagate,
        ]
    } else {
        &[
            manager::HeuristicId::Rounding,
            manager::HeuristicId::FeasibilityJump,
            manager::HeuristicId::Diving,
            manager::HeuristicId::Breakout,
        ]
    };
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
    let submip_raw = st.shared.telemetry.phase_raw(telemetry::Phase::SubMip);
    let lp_ref = st
        .shared
        .telemetry
        .node_lp_raw()
        .max(spec.cfg.heur.lp_floor);
    let has_inc = st.shared.incumbent.is_some();
    let share_pm = if has_tight_gap(st) {
        u64::from(spec.cfg.heur.submip_share_per_mille.get()).min(62)
    } else if has_inc {
        u64::from(spec.cfg.heur.submip_share_per_mille.get()).min(125)
    } else {
        u64::from(spec.cfg.heur.submip_share_per_mille.get())
    };
    let max_submip = lp_ref.saturating_mul(share_pm) / 1_000 + 131_072;
    if submip_raw >= max_submip {
        return None;
    }
    let kind = if has_inc
        && spec.cfg.heur.rins_enabled.is_on()
        && st.heur_mgr.is_due(
            manager::HeuristicId::Rins,
            &st.shared.telemetry,
            has_inc,
            &spec.cfg.heur,
        ) {
        submip::SubMipKind::Rins
    } else if !has_inc
        && st.root_primals.is_some()
        && st.heur_mgr.ledger(manager::HeuristicId::Rens).calls
            < u64::from(spec.cfg.heur.tree_rens_max_runs)
        && st.heur_mgr.is_due(
            manager::HeuristicId::Rens,
            &st.shared.telemetry,
            has_inc,
            &spec.cfg.heur,
        )
    {
        submip::SubMipKind::Rens
    } else if has_inc
        && st.heur_mgr.is_due(
            manager::HeuristicId::LocalBranching,
            &st.shared.telemetry,
            has_inc,
            &spec.cfg.heur,
        )
    {
        submip::SubMipKind::LocalBranching
    } else if has_inc
        && st.heur_mgr.is_due(
            manager::HeuristicId::Proximity,
            &st.shared.telemetry,
            has_inc,
            &spec.cfg.heur,
        )
    {
        submip::SubMipKind::Proximity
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
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => manager::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => manager::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => manager::HeuristicId::Proximity,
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

fn has_tight_gap(st: &CoordinatorState) -> bool {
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
    let gap = inc - &lb;
    if gap <= number::Rational::from(0) {
        return true;
    }
    let scale = inc.abs().max(number::Rational::from(1));

    gap * number::Rational::from(100) <= scale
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

fn remaining_single_work(
    spec: &CoordinatorSpec,
    st: &CoordinatorState,
    unflushed_raw: u64,
) -> Option<u64> {
    spec.cfg.work.work_limit.map(|lim| {
        lim.saturating_sub(
            st.shared
                .telemetry
                .total_raw()
                .saturating_add(unflushed_raw),
        )
    })
}

fn work_limit_reached(spec: &CoordinatorSpec, st: &CoordinatorState) -> bool {
    spec.cfg
        .work
        .work_limit
        .is_some_and(|limit| st.shared.telemetry.total_raw() >= limit)
}

fn emit_progress(
    spec: &CoordinatorSpec,
    st: &mut CoordinatorState,
    runtime: &mut CoordinatorRuntime<'_, '_, '_>,
) {
    let Some(obs) = runtime.observer.as_deref_mut() else {
        return;
    };
    let work_units = runtime
        .prior_work
        .saturating_add(st.shared.telemetry.total_raw());
    if let Some(inc) = st.shared.incumbent_objective()
        && st.last_observed_inc.as_ref() != Some(inc)
    {
        st.last_observed_inc = Some(inc.clone());
        obs.on_event(&executive::ProgressEvent::Incumbent {
            level: spec.active_level,
            objective: inc.clone(),
            work_units,
        });
    }
    if !st.unbounded_relaxation
        && let Some(bound) = st.shared.telemetry.dual_bound()
        && st.last_observed_bound.as_ref() != Some(bound)
    {
        st.last_observed_bound = Some(bound.clone());
        obs.on_event(&executive::ProgressEvent::Bound {
            level: spec.active_level,
            bound: bound.clone(),
            work_units,
        });
    }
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
    let mut ray_frame = clk.push_frame(remaining_work.unwrap_or(u64::MAX / 2));
    let mut piv_rem = 100_000_u32;
    let out = loop {
        let ask = piv_rem.clamp(1, 512);
        let step = lp.solve_with_cancel(ask, ray_frame.clock_mut(), cancel)?;
        piv_rem = piv_rem.saturating_sub(ask);
        let keep_going = matches!(step.verdict(), lp_solver::LpVerdict::PivotLimit)
            && piv_rem > 0
            && !ray_frame.is_expired()
            && !cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire));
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
