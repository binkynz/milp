//! Outer lexicographic multi-level solver orchestrator implementing `LexHoldAndValidity`.
//!
//! Coordinates sequential objective levels over one or more independent components with `Exact`,
//! `Relative`, and `Drop` holds across `Sum` and `Max` component combination, per-level
//! [`component::LevelOptions`] overrides, opaque [`milp_lp::basis::BasisSnapshot`] and
//! [`milp_lp::basis::CrossoverSnapshot`] handoff, `Validity`-filtered cuts/structure/clauses,
//! and exact infeasibility/unboundedness twin verification.
//!
//! # References
//!
//! - M. Ehrgott (2005). Multicriteria Optimization, 2nd edition. Springer, Berlin.

pub mod component;
pub mod holds;

use std::collections::BTreeMap;
use std::sync::Arc;

use thiserror::Error;

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::{check, clock, domain, exec, raw, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;

use crate::executive::coordinator;
use crate::search::state;
use crate::{config, executive, telemetry};

/// Errors raised during lexicographic multi-level orchestration or hold computation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LexError {
    /// Underlying single-level executive failure.
    #[error("executive solve failed: {0}")]
    Executive(Box<executive::ExecutiveError>),
    /// Problem had zero objective levels or an invalid level identifier.
    #[error("problem contains no objective levels")]
    NoLevels,
    /// Multi-component input list was empty or disagreed on level count.
    #[error("invalid multi-component configuration")]
    InvalidComponents,
    /// Hold state violated `HoldSoundness` preconditions.
    #[error("invalid hold state transition")]
    InvalidHoldState,
    /// Exact hold requested before all participating components settled optimal.
    #[error("exact hold requires optimal status on all participating components")]
    UnsettledExactHold,
    /// Relative hold requested without feasible values on all components.
    #[error("relative hold requires feasible values on all components")]
    UnsettledRelativeHold,
    /// Required component objective reading was missing when installing holds.
    #[error("missing component objective reading when computing hold")]
    MissingComponentValue,
    /// Lowered hold limit overflowed exact `i64` row bounds.
    #[error("held level limit overflowed exact row bounds")]
    HoldOverflow,
    /// Lowered hold conflicted with an existing level row range.
    #[error("held level limit is infeasible against existing row range")]
    HoldInfeasible,
    /// Underlying LP solver failed during twin verification.
    #[error("twin verification LP error: {0}")]
    TwinLp(#[from] lp_solver::LpError),
}

impl From<executive::ExecutiveError> for LexError {
    fn from(err: executive::ExecutiveError) -> Self {
        Self::Executive(Box::new(err))
    }
}

/// Caller options for [`LexOrchestrator::solve`] and [`LexOrchestrator::solve_components`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct SolveOptions {
    /// Per-level configuration overrides keyed by [`level::Id`].
    pub level_overrides: BTreeMap<level::Id, component::LevelOptions>,
    /// Per-level multi-component objective combination mode (`Sum` or `Max`).
    pub level_combinations: BTreeMap<level::Id, holds::Combination>,
    /// Optional explicit execution backend (such as a caller-owned [`exec::ThreadPool`]).
    pub execution: Option<exec::Execution>,
    /// Optional unscaled raw model for independent exact checking (single-component).
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map between working problem and `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
    /// Optional pre-verified initial incumbent for single-component solving.
    pub initial_incumbent: Option<state::IncumbentState>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<clock::CancelToken>,
}

impl SolveOptions {
    /// Creates default [`SolveOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit [`exec::Execution`] backend.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.execution = Some(execution);
        self
    }

    /// Attaches per-level configuration overrides for `level`.
    #[must_use]
    pub fn with_level_override(
        mut self,
        level: level::Id,
        options: component::LevelOptions,
    ) -> Self {
        self.level_overrides.insert(level, options);
        self
    }

    /// Sets [`holds::Combination`] (`Sum` or `Max`) for `level`.
    #[must_use]
    pub fn with_level_combination(
        mut self,
        level: level::Id,
        combination: holds::Combination,
    ) -> Self {
        self.level_combinations.insert(level, combination);
        self
    }

    /// Attaches unscaled [`raw::RawModel`] and [`scale::Rescale`] for independent raw checking.
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw_model = Some(raw_model);
        self.rescale = Some(rescale);
        self
    }

    /// Attaches a pre-verified initial incumbent for single-component solving.
    #[must_use]
    pub fn with_initial_incumbent(mut self, incumbent: state::IncumbentState) -> Self {
        self.initial_incumbent = Some(incumbent);
        self
    }

    /// Attaches a cooperative [`clock::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: clock::CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

/// Per-level execution summary recorded inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelOutcomeRecord {
    /// Objective level identifier.
    pub level: level::Id,
    /// Terminal verdict at this level.
    pub verdict: executive::LevelVerdict,
    /// Stop reason at this level.
    pub stop_reason: executive::StopReason,
    /// Combined objective value at this level (or component value for single-component).
    pub objective_value: Option<number::Rational>,
    /// Dual lower bound proved at this level.
    pub dual_bound: Option<number::Rational>,
    /// Hold mode installed for subsequent levels.
    pub hold_kind: holds::HoldKind,
    /// Deterministic telemetry accumulated during this level.
    pub telemetry: telemetry::SearchTelemetry,
    /// Serialized VIPR 1.0 certificate bytes for this level when single-component `certified` mode
    /// and the `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

impl LevelOutcomeRecord {
    /// Creates a [`LevelOutcomeRecord`] summarizing one lexicographic level.
    #[must_use]
    pub fn new(
        level: level::Id,
        verdict: executive::LevelVerdict,
        stop_reason: executive::StopReason,
        objective_value: Option<number::Rational>,
        dual_bound: Option<number::Rational>,
        hold_kind: holds::HoldKind,
        telemetry: telemetry::SearchTelemetry,
    ) -> Self {
        Self {
            level,
            verdict,
            stop_reason,
            objective_value,
            dual_bound,
            hold_kind,
            telemetry,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }

    /// Attaches a serialized per-level VIPR certificate to this record.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_proof(mut self, proof: Option<Vec<u8>>) -> Self {
        self.vipr_proof = proof;
        self
    }
}

/// Canonical multi-level lexicographic solve outcome returned by [`LexOrchestrator`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Aggregate terminal verdict across all solved levels.
    pub verdict: executive::LevelVerdict,
    /// Stop cause terminating the solve.
    pub stop_reason: executive::StopReason,
    /// Exact objective values across all problem levels for the final incumbent, if any.
    pub level_values: Vec<number::Rational>,
    /// Dual lower bounds per level in priority order.
    pub dual_bounds: Vec<Option<number::Rational>>,
    /// Per-level execution summaries.
    pub levels: Vec<LevelOutcomeRecord>,
    /// Best verified primal incumbent (for single-component solves), if any.
    pub incumbent: Option<state::IncumbentState>,
    /// Per-component incumbents (populated for multi-component solves).
    pub component_incumbents: Vec<Option<state::IncumbentState>>,
    /// Verified improving integral recession ray if unbounded or infeasible-or-unbounded.
    pub ray: Option<certificate::Ray>,
    /// Level at which `ray` improves the objective, if present.
    pub ray_level: Option<level::Id>,
    /// Aggregated deterministic search telemetry across all levels and components.
    pub telemetry: telemetry::SearchTelemetry,
    /// Serialized VIPR 1.0 certificate bytes when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

impl SolveOutcome {
    /// Creates a [`SolveOutcome`] from terminal verdict, stop reason, and telemetry.
    #[must_use]
    pub fn new(
        verdict: executive::LevelVerdict,
        stop_reason: executive::StopReason,
        telemetry: telemetry::SearchTelemetry,
    ) -> Self {
        Self {
            verdict,
            stop_reason,
            level_values: Vec::new(),
            dual_bounds: Vec::new(),
            levels: Vec::new(),
            incumbent: None,
            component_incumbents: Vec::new(),
            ray: None,
            ray_level: None,
            telemetry,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }

    /// Attaches a serialized per-level VIPR certificate to this record.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_proof(mut self, proof: Option<Vec<u8>>) -> Self {
        self.vipr_proof = proof;
        self
    }
}

/// Outer lexicographic multi-level orchestrator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LexOrchestrator;

impl LexOrchestrator {
    /// Creates a [`LexOrchestrator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Solves a single-component `problem` across all lexicographic levels under `cfg` and `opts`.
    pub fn solve(
        &self,
        problem: Arc<problem::MipProblem>,
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
    ) -> Result<SolveOutcome, LexError> {
        self.solve_with_observer(problem, cfg, opts, None)
    }

    /// Solves a single-component `problem` while streaming read-only progress events to `observer`.
    pub fn solve_with_observer(
        &self,
        problem: Arc<problem::MipProblem>,
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
        observer: Option<&mut dyn executive::ProgressObserver>,
    ) -> Result<SolveOutcome, LexError> {
        let mut comp = component::ComponentInput::new(problem);
        if let (Some(rm), Some(rs)) = (&opts.raw_model, &opts.rescale) {
            comp = comp.with_raw(Arc::clone(rm), Arc::clone(rs));
        }

        self.solve_components_with_observer(&[comp], cfg, opts, observer)
    }

    /// Solves one or more independent `components` across all shared lexicographic levels,
    /// enforcing `Sum`/`Max` holds, `Validity` filtering, and twin verification.
    pub fn solve_components(
        &self,
        components: &[component::ComponentInput],
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
    ) -> Result<SolveOutcome, LexError> {
        self.solve_components_with_observer(components, cfg, opts, None)
    }

    /// Solves one or more independent `components` across all shared lexicographic levels while
    /// delivering read-only progress events to `observer`.
    pub fn solve_components_with_observer(
        &self,
        components: &[component::ComponentInput],
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
        mut observer: Option<&mut dyn executive::ProgressObserver>,
    ) -> Result<SolveOutcome, LexError> {
        let first_comp = components.first().ok_or(LexError::InvalidComponents)?;
        let level_defs: Vec<(level::Id, level::Level)> = first_comp
            .problem
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        if level_defs.is_empty() {
            return Err(LexError::NoLevels);
        }
        for comp in components {
            if comp.problem.objectives().levels().count() != level_defs.len() {
                return Err(LexError::InvalidComponents);
            }
        }

        let base_execution = match &opts.execution {
            Some(ex) => ex.clone(),
            None => cfg
                .execution
                .to_core_execution()
                .map_err(executive::ExecutiveError::from)?,
        };
        let solve_id = match &base_execution {
            exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
            _ => exec::SolveId::new(1),
        };

        let mut hold_table = holds::HoldTable::new(level_defs.len(), components.len());
        let mut handoffs = vec![component::WarmStartHandoff::new(); components.len()];
        let mut comp_incumbents: Vec<Option<state::IncumbentState>> = vec![None; components.len()];
        if components.len() == 1
            && let Some(ref init_inc) = opts.initial_incumbent
            && let Some(slot) = comp_incumbents.first_mut()
        {
            *slot = Some(init_inc.clone());
        }
        let mut level_records = Vec::with_capacity(level_defs.len());
        let mut dual_bounds = Vec::with_capacity(level_defs.len());
        let mut agg_tel =
            telemetry::SearchTelemetry::new(cfg.work.family_weights(), cfg.heur.lp_floor);
        let mut level0_root_dual: Option<number::Rational> = None;

        #[cfg(feature = "vipr")]
        let mut last_vipr_proof: Option<Vec<u8>> = None;

        let coordinator_drv = coordinator::EpochCoordinator::new();
        let mut final_verdict = executive::LevelVerdict::Optimal;
        let mut final_stop = executive::StopReason::Completed;
        let mut final_ray: Option<certificate::Ray> = None;
        let mut final_ray_level: Option<level::Id> = None;
        let mut any_unsettled = false;

        for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
            let has_level_work_override = opts
                .level_overrides
                .get(&lvl_id)
                .and_then(|ov| ov.work_limit)
                .is_some();
            let mut level_cfg = opts
                .level_overrides
                .get(&lvl_id)
                .map_or(*cfg, |ov| ov.apply_to(cfg));
            if !has_level_work_override && let Some(global_limit) = cfg.work.work_limit {
                let remaining = global_limit.saturating_sub(agg_tel.total_raw());
                if remaining == 0 {
                    final_stop = executive::StopReason::WorkLimit;
                    final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                        executive::LevelVerdict::Feasible
                    } else {
                        executive::LevelVerdict::Unknown
                    };
                    break;
                }
                level_cfg.work.work_limit = Some(remaining);
            }
            let level_cfg_arc = Arc::new(level_cfg);
            let combine = opts
                .level_combinations
                .get(&lvl_id)
                .copied()
                .unwrap_or(holds::Combination::Sum);

            if let Some(obs) = observer.as_deref_mut() {
                obs.on_event(&executive::ProgressEvent::LevelStarted { level: lvl_id });
            }

            let mut comp_results = Vec::with_capacity(components.len());
            let mut readings = Vec::with_capacity(components.len());
            let mut any_infeasible = false;
            let mut any_unbounded = false;
            let mut any_inf_or_unb = false;
            let mut level_stop = executive::StopReason::Completed;
            let mut all_optimal = true;
            #[cfg(feature = "vipr")]
            let mut level_vipr_proof: Option<Vec<u8>> = None;

            for (c_idx, comp) in components.iter().enumerate() {
                let held_limits = hold_table.active_holds_for_component(c_idx, lvl_idx);
                let held_problem = match holds::apply_holds_to_problem(&comp.problem, &held_limits)
                {
                    Ok(p) => Arc::new(p),
                    Err(LexError::HoldInfeasible) => {
                        any_infeasible = true;
                        break;
                    }
                    Err(err) => return Err(err),
                };

                let (warm_basis, warm_cross) = handoffs
                    .get(c_idx)
                    .map_or((None, None), |h| h.for_level(&hold_table, lvl_id));

                let mut spec = coordinator::CoordinatorSpec::from_request(
                    &executive::SolveRequest::new(Arc::clone(&held_problem), lvl_id)
                        .with_held(held_limits.clone())
                        .with_warm_start(warm_basis, warm_cross),
                    Arc::clone(&level_cfg_arc),
                    base_execution.clone(),
                    solve_id,
                )
                .with_hold_table(hold_table.clone());
                if lvl_idx == 0 && components.len() == 1 {
                    spec = spec.with_initial_incumbent(opts.initial_incumbent.clone());
                }
                if let (Some(rm), Some(rs)) = (&comp.raw_model, &comp.rescale) {
                    spec.raw_model = Some(Arc::clone(rm));
                    spec.rescale = Some(Arc::clone(rs));
                }

                let prior_work = agg_tel.total_raw();
                let runtime_obs = if components.len() == 1 {
                    observer.as_deref_mut()
                } else {
                    None
                };
                let mut res = coordinator_drv.solve_level(
                    spec,
                    coordinator::CoordinatorRuntime::new(opts.cancel.as_ref())
                        .with_prior_work(prior_work)
                        .with_observer(runtime_obs),
                )?;

                // Twin verification for Infeasible / Unbounded / InfeasibleOrUnbounded.
                if res.verdict == executive::LevelVerdict::Infeasible
                    && let Some(inc) = &res.incumbent
                    && check::check_problem(
                        &held_problem,
                        &inc.candidate.values,
                        check::CheckMode::Integral,
                    )
                    .is_ok()
                {
                    res.verdict = executive::LevelVerdict::Feasible;
                }
                if matches!(
                    res.verdict,
                    executive::LevelVerdict::Unbounded
                        | executive::LevelVerdict::InfeasibleOrUnbounded
                ) {
                    if let Some(ref ray) = res.ray
                        && ray.check(&held_problem, lvl_id, &[], &[]).is_err()
                    {
                        res.ray = None;
                    }
                    if res.verdict == executive::LevelVerdict::InfeasibleOrUnbounded
                        && let Some(is_feas) =
                            twin_check_lp_feasible(&held_problem, opts.cancel.as_ref())?
                    {
                        if !is_feas {
                            res.verdict = executive::LevelVerdict::Infeasible;
                            res.ray = None;
                        } else if res.ray.is_some() && res.incumbent.is_some() {
                            res.verdict = executive::LevelVerdict::Unbounded;
                        }
                    }
                }

                #[cfg(feature = "vipr")]
                if let Some(bytes) = res.vipr_proof.take() {
                    if components.len() == 1 {
                        level_vipr_proof = Some(bytes.clone());
                    }
                    last_vipr_proof = Some(bytes);
                }

                // Update carried component incumbent if a better or level-valid one was found.
                if let Some(ref inc) = res.incumbent {
                    if let Some(dst) = comp_incumbents.get_mut(c_idx) {
                        *dst = Some(inc.clone());
                    }
                } else if let Some(prev_inc) = comp_incumbents.get(c_idx).and_then(|o| o.as_ref())
                    && check::check_problem(
                        &held_problem,
                        &prev_inc.candidate.values,
                        check::CheckMode::Integral,
                    )
                    .is_ok()
                    && res.verdict != executive::LevelVerdict::Infeasible
                {
                    // Previous level's incumbent still satisfies held constraints at this level.
                    if res.verdict == executive::LevelVerdict::Unknown {
                        res.verdict = executive::LevelVerdict::Feasible;
                    }
                }

                // Update warm-start handoff for next level with exact level-entry validity.
                if let Some(handoff) = handoffs.get_mut(c_idx) {
                    let b_val = hold_table.level_entry_validity(lvl_id);
                    handoff.capture(res.basis.clone(), b_val, res.crossover);
                }

                agg_tel.merge_delta(telemetry_to_delta(&res.telemetry));

                match res.verdict {
                    executive::LevelVerdict::Optimal => {}
                    executive::LevelVerdict::Feasible => {
                        all_optimal = false;
                    }
                    executive::LevelVerdict::Infeasible => {
                        all_optimal = false;
                        any_infeasible = true;
                    }
                    executive::LevelVerdict::Unbounded => {
                        all_optimal = false;
                        any_unbounded = true;
                        final_ray = res.ray.clone();
                        final_ray_level = Some(lvl_id);
                    }
                    executive::LevelVerdict::InfeasibleOrUnbounded => {
                        all_optimal = false;
                        any_inf_or_unb = true;
                        final_ray = res.ray.clone();
                        final_ray_level = Some(lvl_id);
                    }
                    executive::LevelVerdict::Unknown => {
                        all_optimal = false;
                    }
                }
                if res.stop_reason != executive::StopReason::Completed {
                    level_stop = res.stop_reason;
                }

                let val_opt = res
                    .incumbent
                    .as_ref()
                    .map(|i| i.candidate.active_value.clone())
                    .or_else(|| {
                        comp_incumbents
                            .get(c_idx)
                            .and_then(|o| o.as_ref())
                            .and_then(|i| i.candidate.level_values.get(lvl_id.slot()).cloned())
                    });
                readings.push((val_opt, comp.participation));
                comp_results.push(res);
            }

            if lvl_idx == 0 {
                level0_root_dual = comp_results
                    .first()
                    .and_then(|r| r.telemetry.root_dual_bound().cloned());
            }
            let level_dual = combine_dual_bounds(combine, &comp_results);
            dual_bounds.push(level_dual.clone());
            let level_obj_val = combine_incumbent_values(combine, &readings);

            let is_last = lvl_idx + 1 == level_defs.len();
            let has_level_work_override = opts
                .level_overrides
                .get(&lvl_id)
                .and_then(|ov| ov.work_limit)
                .is_some();
            let can_advance_unsettled = !is_last
                && !any_infeasible
                && !any_unbounded
                && !any_inf_or_unb
                && has_level_work_override
                && level_stop == executive::StopReason::WorkLimit;

            let (level_verdict, hold_kind, advanced_unsettled) = if any_infeasible {
                (
                    executive::LevelVerdict::Infeasible,
                    holds::HoldKind::None,
                    false,
                )
            } else if any_unbounded {
                (
                    executive::LevelVerdict::Unbounded,
                    holds::HoldKind::None,
                    false,
                )
            } else if any_inf_or_unb {
                (
                    executive::LevelVerdict::InfeasibleOrUnbounded,
                    holds::HoldKind::None,
                    false,
                )
            } else if all_optimal {
                let hk = if !is_last {
                    let rec = hold_table.install_hold(
                        lvl_idx,
                        lvl_def.rule(),
                        holds::LevelStatus::Optimal,
                        combine,
                        &readings,
                    )?;
                    rec.kind
                } else {
                    holds::HoldKind::None
                };
                (executive::LevelVerdict::Optimal, hk, false)
            } else if can_advance_unsettled {
                let all_vals = readings.iter().all(|(v, _)| v.is_some());
                if !matches!(lvl_def.rule(), level::Rule::Exact) && all_vals {
                    let rec = hold_table.install_hold(
                        lvl_idx,
                        lvl_def.rule(),
                        holds::LevelStatus::Feasible,
                        combine,
                        &readings,
                    )?;
                    (executive::LevelVerdict::Feasible, rec.kind, true)
                } else {
                    hold_table.mark_dropped(lvl_idx);
                    let v = if level_obj_val.is_some() {
                        executive::LevelVerdict::Feasible
                    } else {
                        executive::LevelVerdict::Unknown
                    };
                    (v, holds::HoldKind::Drop, true)
                }
            } else if level_obj_val.is_some() {
                (
                    executive::LevelVerdict::Feasible,
                    holds::HoldKind::None,
                    false,
                )
            } else {
                (
                    executive::LevelVerdict::Unknown,
                    holds::HoldKind::None,
                    false,
                )
            };

            let level_tel = comp_results
                .first()
                .map_or_else(telemetry::SearchTelemetry::default, |r| r.telemetry.clone());
            let level_rec = LevelOutcomeRecord::new(
                lvl_id,
                level_verdict,
                level_stop,
                level_obj_val,
                level_dual,
                hold_kind,
                level_tel,
            );
            #[cfg(feature = "vipr")]
            let level_rec = level_rec.with_vipr_proof(level_vipr_proof);
            level_records.push(level_rec);

            if let Some(obs) = observer.as_deref_mut() {
                obs.on_event(&executive::ProgressEvent::LevelFinished {
                    level: lvl_id,
                    verdict: level_verdict,
                    work_units: agg_tel.total_raw(),
                });
            }

            if any_infeasible {
                final_verdict = executive::LevelVerdict::Infeasible;
                final_stop = executive::StopReason::Completed;
                break;
            }
            if any_unbounded {
                final_verdict = executive::LevelVerdict::Unbounded;
                final_stop = executive::StopReason::Completed;
                break;
            }
            if any_inf_or_unb {
                final_verdict = executive::LevelVerdict::InfeasibleOrUnbounded;
                final_stop = executive::StopReason::Completed;
                break;
            }
            if advanced_unsettled {
                any_unsettled = true;
                continue;
            }
            if level_stop != executive::StopReason::Completed || !all_optimal {
                final_stop = level_stop;
                final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                    executive::LevelVerdict::Feasible
                } else {
                    executive::LevelVerdict::Unknown
                };
                break;
            }
            if any_unsettled && is_last {
                final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                    executive::LevelVerdict::Feasible
                } else {
                    executive::LevelVerdict::Unknown
                };
            }
        }

        let single_incumbent = if components.len() == 1 {
            comp_incumbents.first().cloned().flatten()
        } else {
            None
        };
        let level_values = if let Some(ref inc) = single_incumbent {
            inc.candidate.level_values.clone()
        } else {
            level_records
                .iter()
                .filter_map(|r| r.objective_value.clone())
                .collect()
        };

        if let Some(root_dual) =
            level0_root_dual.or_else(|| dual_bounds.first().and_then(|o| o.clone()))
        {
            agg_tel.set_root_dual_bound(root_dual);
        }
        agg_tel.update_bounds(
            dual_bounds.first().and_then(|o| o.clone()),
            level_values.first().cloned(),
        );

        Ok(SolveOutcome {
            verdict: final_verdict,
            stop_reason: final_stop,
            level_values,
            dual_bounds,
            levels: level_records,
            incumbent: single_incumbent,
            component_incumbents: comp_incumbents,
            ray: final_ray,
            ray_level: final_ray_level,
            telemetry: agg_tel,
            #[cfg(feature = "vipr")]
            vipr_proof: last_vipr_proof,
        })
    }
}

fn combine_dual_bounds(
    combine: holds::Combination,
    results: &[executive::LevelResult],
) -> Option<number::Rational> {
    if results.is_empty() {
        return None;
    }
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for r in results {
                let b = r.dual_bound.as_ref()?;
                sum = sum + b;
            }
            Some(sum)
        }
        holds::Combination::Max => results
            .iter()
            .filter_map(|r| r.dual_bound.as_ref())
            .max()
            .cloned(),
    }
}

fn combine_incumbent_values(
    combine: holds::Combination,
    readings: &[(Option<number::Rational>, holds::Participation)],
) -> Option<number::Rational> {
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for (v_opt, _) in readings {
                let v = v_opt.as_ref()?;
                sum = sum + v;
            }
            Some(sum)
        }
        holds::Combination::Max => {
            let has_taking = readings
                .iter()
                .any(|(_, p)| *p == holds::Participation::Taking);
            if has_taking {
                let vals: Option<Vec<&number::Rational>> = readings
                    .iter()
                    .filter(|(_, p)| *p == holds::Participation::Taking)
                    .map(|(v, _)| v.as_ref())
                    .collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            } else {
                let vals: Option<Vec<&number::Rational>> =
                    readings.iter().map(|(v, _)| v.as_ref()).collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            }
        }
    }
}

fn telemetry_to_delta(tel: &telemetry::SearchTelemetry) -> telemetry::TelemetryDelta {
    let mut d = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
    for phase in telemetry::Phase::ALL {
        d.record_phase(phase, tel.phase_raw(phase));
    }
    d.node_lp_raw = tel.node_lp_raw();
    d.heur_lp_raw = tel.heur_lp_raw();
    d.nodes_processed = tel.nodes_processed();
    d.nodes_pruned = tel.nodes_pruned();
    d.nodes_branched = tel.nodes_branched();
    d.strong_probes = tel.strong_probes();
    d.cuts_generated = tel.cuts_generated();
    d.cuts_applied = tel.cuts_applied();
    d.conflicts_learned = tel.conflicts_learned();
    d.incumbents_found = tel.incumbents_found();
    d.clock_delta = Some(clock::ClockDelta::new(
        clock::WorkerId::MAIN,
        *tel.global_clock().stats(),
        tel.total_raw(),
    ));

    d
}

fn twin_check_lp_feasible(
    problem: &problem::MipProblem,
    cancel: Option<&clock::CancelToken>,
) -> Result<Option<bool>, LexError> {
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
        let range = row_def.domain_range();
        if terms.is_empty() {
            if !range.contains(0) {
                return Ok(Some(false));
            }
            continue;
        }
        builder.add_row(terms, range)?;
    }
    builder.set_objective(raw::RawSense::Minimize, Vec::new())?;
    let mut lp = match builder.build_with_options(lp_solver::LpOptions::default()) {
        Ok(lp) => lp,
        Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
            return Ok(Some(false));
        }
        Err(err) => return Err(err.into()),
    };
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = lp.solve_with_cancel(100_000, &mut clk, cancel.map(clock::CancelToken::as_atomic))?;
    match out.verdict() {
        lp_solver::LpVerdict::Optimal => Ok(Some(true)),
        lp_solver::LpVerdict::Infeasible => Ok(Some(false)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_exact::number;

    use crate::config;
    use crate::lex::{self, component, holds};

    #[test]
    fn hold_table_enforces_drop_cascade_and_no_stale_cut_leakage() {
        let mut table = holds::HoldTable::new(3, 2);
        let l0 = level::Id::new(0);
        let l1 = level::Id::new(1);
        let l2 = level::Id::new(2);

        // Exact hold requires Optimal.
        assert!(
            table
                .install_hold(
                    0,
                    level::Rule::Exact,
                    holds::LevelStatus::Feasible,
                    holds::Combination::Max,
                    &[
                        (
                            Some(number::Rational::from(3)),
                            holds::Participation::Taking
                        ),
                        (Some(number::Rational::from(9)), holds::Participation::Idle),
                    ],
                )
                .is_err()
        );

        // Max combination holds both components at max over Taking components (3).
        let r0 = table
            .install_hold(
                0,
                level::Rule::Exact,
                holds::LevelStatus::Optimal,
                holds::Combination::Max,
                &[
                    (
                        Some(number::Rational::from(3)),
                        holds::Participation::Taking,
                    ),
                    (Some(number::Rational::from(9)), holds::Participation::Idle),
                ],
            )
            .unwrap();
        assert_eq!(r0.kind, holds::HoldKind::Exact);
        assert_eq!(
            r0.limits,
            vec![number::Rational::from(3), number::Rational::from(3)]
        );

        table
            .install_hold(
                1,
                level::Rule::Absolute { amount: 2 },
                holds::LevelStatus::Feasible,
                holds::Combination::Sum,
                &[
                    (
                        Some(number::Rational::from(4)),
                        holds::Participation::Taking,
                    ),
                    (
                        Some(number::Rational::from(5)),
                        holds::Participation::Taking,
                    ),
                ],
            )
            .unwrap();

        let after_0 = level::View::new(l0, level::Position::Earlier).after();
        let after_1 = level::View::new(l1, level::Position::Earlier).after();
        assert!(table.is_valid_at(after_0, l2, None));
        assert!(table.is_valid_at(after_1, l2, None));

        // Dropping hold 0 cascades Drop to hold 1 and invalidates both After(0) and After(1).
        table.drop_hold(0, 2);
        assert!(!table.is_valid_at(after_0, l2, None));
        assert!(!table.is_valid_at(after_1, l2, None));

        // BasisSnapshot handoff rejects stale After(0) validity fail-closed, while preserving
        // CrossoverSnapshot unconditionally.
        let mut handoff = component::WarmStartHandoff::new();
        handoff.capture(None, after_0, None);
        let (b, _) = handoff.for_level(&table, l2);
        assert!(b.is_none());
        let _ = (validity::Region::Global, space_node::Lineage::default());
    }

    #[test]
    fn lex_orchestrator_solves_two_level_mip_with_exact_hold() {
        // min x + y s.t. x + y >= 1 (x, y binary), then min y (unique opt: x=1, y=0).
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj0 = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        let obj1 = b.objective(vec![(y, 1)]).unwrap();
        b.level(level::Level::new(
            obj0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            obj1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let cfg = config::EngineConfig::default();
        let outcome = lex::LexOrchestrator::new()
            .solve(problem, &cfg, &lex::SolveOptions::new())
            .unwrap();
        assert_eq!(outcome.level_values.len(), 2);
        assert_eq!(
            outcome.level_values.first(),
            Some(&number::Rational::from(1))
        );
        assert_eq!(
            outcome.level_values.get(1),
            Some(&number::Rational::from(0))
        );
    }
}
