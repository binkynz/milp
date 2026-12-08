//! Coordinator-owned single-level shared state snapshots, presolve setup, and result assembly.

use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_core::invariant;
use milp_core::model::{level, problem};
use milp_core::row_origin;
use milp_core::space::{acceptor, validity};
use milp_core::{certificate, clock, domain};
use milp_cuts::{cut, pool};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, structure, symmetry as lp_symmetry};
use milp_presolve::{outcome as presolve_outcome, postsolve, primal, scheduler as presolve_sched};

use crate::config::{self, types};
use crate::metrics;
use crate::node::{conflict, pseudocost, reduced_costs, state, store};
use crate::schedule;
use crate::solve::{self, barrier};
#[cfg(feature = "vipr")]
use crate::vipr::{self, basis as vipr_basis, leaf};

#[derive(Clone, Default)]
pub(crate) struct IncumbentArcSnapshot {
    pub level_values: Option<Vec<number::Rational>>,
    pub exact_tie: Option<Vec<number::Rational>>,
    pub values: Option<Arc<Vec<i64>>>,
}

#[derive(Clone)]
pub(crate) struct CutArcSnapshot {
    pub shared_cuts: Arc<Vec<(row_origin::RowRef, cut::Cut)>>,
    pub cut_pool: Arc<pool::CutPool>,
    pub cuts_rev: u64,
}

#[derive(Clone)]
pub(crate) struct LearningArcSnapshot {
    pub global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    pub conflict_clauses: Arc<conflict::ConflictClauseStore>,
    pub clauses_rev: u64,
    pub pseudocosts: Arc<pseudocost::PseudocostTable>,
}

pub(crate) struct SharedArcCache {
    pub root_primals: Option<Arc<Vec<f64>>>,
    pub incumbent: IncumbentArcSnapshot,
    pub cuts: CutArcSnapshot,
    pub learning: LearningArcSnapshot,
}

impl SharedArcCache {
    pub(crate) fn new(shared: &state::SharedState) -> Self {
        Self {
            root_primals: None,
            incumbent: IncumbentArcSnapshot::default(),
            cuts: CutArcSnapshot {
                shared_cuts: Arc::new(Vec::new()),
                cut_pool: Arc::new(shared.cuts.cut_pool.clone()),
                cuts_rev: 1,
            },
            learning: LearningArcSnapshot {
                global_fixings: Arc::new(shared.tree.global_fixings.clone()),
                conflict_clauses: Arc::new(shared.cuts.conflict_clauses.clone()),
                clauses_rev: 1,
                pseudocosts: Arc::new(shared.tree.pseudocosts.clone()),
            },
        }
    }

    pub(crate) fn refresh_cuts(&mut self, shared: &state::SharedState, active_level: level::Id) {
        let cuts: Vec<(row_origin::RowRef, cut::Cut)> = shared
            .cuts
            .cut_pool
            .active_cuts_valid_at(active_level, None)
            .into_iter()
            .map(|(rref, c)| (rref, c.clone()))
            .collect();
        self.cuts.shared_cuts = Arc::new(cuts);
        self.cuts.cut_pool = Arc::new(shared.cuts.cut_pool.clone());
        self.cuts.cuts_rev = self.cuts.cuts_rev.saturating_add(1);
    }

    pub(crate) fn refresh_pool_metadata(&mut self, shared: &state::SharedState) {
        self.cuts.cut_pool = Arc::new(shared.cuts.cut_pool.clone());
    }

    pub(crate) fn refresh_clauses(&mut self, shared: &state::SharedState) {
        self.learning.conflict_clauses = Arc::new(shared.cuts.conflict_clauses.clone());
        self.learning.clauses_rev = self.learning.clauses_rev.saturating_add(1);
    }

    pub(crate) fn refresh_pseudocosts(&mut self, shared: &state::SharedState) {
        self.learning.pseudocosts = Arc::new(shared.tree.pseudocosts.clone());
    }

    pub(crate) fn refresh_fixings(&mut self, shared: &state::SharedState) {
        self.learning.global_fixings = Arc::new(shared.tree.global_fixings.clone());
    }

    pub(crate) fn clear_on_root_restart(
        &mut self,
        shared: &state::SharedState,
        active_level: level::Id,
    ) {
        self.root_primals = None;
        self.incumbent = IncumbentArcSnapshot::default();
        self.refresh_fixings(shared);
        self.refresh_cuts(shared, active_level);
        self.refresh_clauses(shared);
        self.refresh_pseudocosts(shared);
    }
}

pub(crate) struct SharedSearchState {
    pub ctx: Arc<state::LevelContext>,
    pub state: state::SharedState,
    pub cache: SharedArcCache,
}

#[derive(Default)]
pub(crate) struct LevelRootWarm {
    pub basis: Option<basis::BasisSnapshot>,
    pub crossover: Option<basis::CrossoverSnapshot>,
    pub reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RelaxationBoundedness {
    #[default]
    Unproven,
    Bounded,
    Unbounded,
}

#[derive(Default)]
pub(crate) struct RootStatusFlags {
    pub verified_ray: Option<certificate::Ray>,
    pub relaxation_status: RelaxationBoundedness,
}

#[derive(Default)]
pub(crate) struct ObserverWatermarks {
    pub last_observed_inc: Option<number::Rational>,
    pub last_observed_bound: Option<number::Rational>,
}

pub(crate) struct RootSearchState {
    pub primals: Option<Vec<f64>>,
    pub last_node_primals: Option<Vec<f64>>,
    pub warm: LevelRootWarm,
    pub status: RootStatusFlags,
    pub observers: ObserverWatermarks,
}

pub(crate) struct SearchSchedulerState {
    pub policy: schedule::PolicyState,
    pub paused_nodes: BTreeMap<clock::WorkerId, store::NodeRecord>,
    pub pending_sb: Option<schedule::PendingStrongBranch>,
    pub generation: u16,
    pub nodes_at_generation_start: u64,
}

#[derive(Default)]
pub(crate) struct LevelProofState {
    #[cfg(feature = "vipr")]
    pub recorder: Option<vipr::ViprRecorder>,
    #[cfg(feature = "vipr")]
    pub root_claim: Option<vipr_basis::ProvedClaim>,
}

/// Decomposed coordinator-owned mutable state (`shared`, `root`, `scheduler`, `proof`) for a
/// single lexicographic level solve (`BarrierRunner` owns the worker slots).
pub(crate) struct LevelState {
    pub shared: SharedSearchState,
    pub root: RootSearchState,
    pub scheduler: SearchSchedulerState,
    #[cfg_attr(
        not(feature = "vipr"),
        expect(dead_code, reason = "populates VIPR proof recorder under feature vipr")
    )]
    pub proof: LevelProofState,
}

#[cfg(feature = "vipr")]
pub(crate) fn emit_vipr_into_result(
    rec: &mut vipr::ViprRecorder,
    inc_vals: Option<&[number::Rational]>,
    inc_obj: Option<&number::Rational>,
    fallback_root_claim: Option<&vipr_basis::ProvedClaim>,
    res: &mut solve::LevelResult,
) -> Result<(), solve::SolveError> {
    match rec.finish_and_emit_status(inc_vals, inc_obj, fallback_root_claim) {
        Ok(emitted) => {
            let proven_level = res.stop_reason == solve::StopReason::Completed
                && matches!(
                    res.verdict,
                    solve::LevelVerdict::Optimal | solve::LevelVerdict::Infeasible
                );
            res.vipr_status =
                if proven_level && emitted.claim_state == vipr::ProofClaimState::Proven {
                    vipr::ViprStatus::Certified
                } else {
                    vipr::ViprStatus::NotProven
                };
            res.vipr_proof = Some(emitted.bytes);
            Ok(())
        }
        Err(vipr::ViprError::ProofCapExceeded { .. }) => {
            res.vipr_status = vipr::ViprStatus::BudgetCapped;
            res.vipr_proof = None;
            Ok(())
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(feature = "vipr")]
pub(crate) fn attach_early_presolve_vipr(
    recorder: Option<&mut vipr::ViprRecorder>,
    mut res: solve::LevelResult,
) -> Result<solve::LevelResult, solve::SolveError> {
    if let Some(rec) = recorder {
        emit_vipr_into_result(rec, None, None, None, &mut res)?;
    }

    Ok(res)
}

pub(crate) fn maybe_detect_symmetry(spec: &solve::LevelSpec, st: &mut LevelState) {
    let cfg = &spec.execution.cfg;
    if cfg.runtime.certified.is_on()
        || !cfg.search.symmetry.enabled.is_on()
        || st.shared.ctx.symmetry.is_some()
    {
        return;
    }
    let should_trigger = match cfg.search.symmetry.detection_point {
        types::SymmetryDetectionPoint::Root => true,
        types::SymmetryDetectionPoint::FirstBranch => {
            st.shared.state.metrics.nodes_processed() > st.scheduler.nodes_at_generation_start
        }
    };
    if !should_trigger {
        return;
    }

    let prob = &st.shared.ctx.problems.problem;
    let active_level = st.shared.ctx.objective.active_level;
    let mut boxes: Vec<lp_symmetry::ColumnBox> = prob
        .columns()
        .iter()
        .map(|(_, c)| {
            let b = c.domain_bounds();
            lp_symmetry::ColumnBox::new(b.lower(), b.upper())
        })
        .collect();
    for fixing in &st.shared.state.tree.global_fixings {
        if fixing.validity.reach().holds_at(active_level)
            && fixing.validity.region() == validity::Region::Global
            && let Some(cb) = boxes.get_mut(fixing.column.slot())
        {
            match fixing.side {
                domain::Side::Lower if fixing.value > cb.lower => cb.lower = fixing.value,
                domain::Side::Upper if fixing.value < cb.upper => cb.upper = fixing.value,
                _ => {}
            }
        }
    }

    let mut det_clock =
        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    let opts = cfg.search.symmetry.to_symmetry_options();
    let no_hold = primal::NoHold::new();
    let out = lp_symmetry::detect_symmetries(prob, &boxes, &no_hold, opts, &mut det_clock);
    let clock_delta = det_clock.take_delta();
    let raw_spent = clock_delta.raw_units();
    if raw_spent > 0 {
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.record_phase(metrics::Phase::PropagationConflict, raw_spent);
        d.work.clock_delta = Some(clock_delta);
        st.shared.state.metrics.merge_delta(d);
    }
    Arc::make_mut(&mut st.shared.ctx).symmetry = Some(Arc::new(out.model));
}

pub(crate) fn early_presolve_result(
    cfg: &config::EngineConfig,
    mut init_clock: clock::WorkClock,
    presolve_raw: u64,
    verdict: solve::LevelVerdict,
    stop: solve::StopReason,
) -> solve::LevelResult {
    let mut metrics_state = metrics::SearchMetrics::new(
        cfg.control.work.family_weights(),
        cfg.search.heur.pace.lp_floor.get(),
    );
    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    d.record_phase(metrics::Phase::Presolve, presolve_raw);
    d.work.clock_delta = Some(init_clock.take_delta());
    metrics_state.commit_barrier_epoch([d], None, None);

    solve::LevelResult::new(verdict, stop, metrics_state)
}

pub(crate) fn set_root_primals(st: &mut LevelState, primals: Option<Vec<f64>>) {
    st.shared.cache.root_primals = primals.as_ref().map(|p| Arc::new(p.clone()));
    st.root.primals = primals;
}

pub(crate) fn record_root_reduced_costs(
    spec: &solve::LevelSpec,
    st: &mut LevelState,
    runner: &barrier::BarrierRunner,
    safe_bound: Option<&number::Rational>,
    reduced_costs: &[lp_node::SafeReducedCost],
) {
    let cfg = &spec.execution.cfg;
    if cfg.relaxation.cuts.policy.root_fixing.is_off() || cfg.runtime.certified.is_on() {
        return;
    }
    let Some(sb) = safe_bound else {
        return;
    };
    let mut effective_fixings = st.shared.state.tree.global_fixings.clone();
    if let Some(slot_arc) = runner.slots.first() {
        let slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let validity = st.shared.ctx.objective.base_validity;
        for entry in slot.state.relaxation.trail.entries() {
            if entry.depth == 0 {
                effective_fixings.push(reduced_costs::GlobalFixing::new(
                    entry.column,
                    entry.side,
                    entry.new_value,
                    entry.validity,
                ));
            }
        }
        for src in reduced_costs {
            if let Some(lp_bounds) = slot.state.relaxation.node_lp.col_bounds(src.column) {
                effective_fixings.push(reduced_costs::GlobalFixing::new(
                    src.column,
                    domain::Side::Lower,
                    lp_bounds.lower(),
                    validity,
                ));
                effective_fixings.push(reduced_costs::GlobalFixing::new(
                    src.column,
                    domain::Side::Upper,
                    lp_bounds.upper(),
                    validity,
                ));
            }
        }
    }
    let Some(table) = reduced_costs::SafeReducedCostTable::from_root_outcome(
        st.shared.ctx.objective.active_level,
        &st.shared.ctx.problems.problem,
        st.shared.ctx.objective.cutoff_config,
        st.shared.ctx.objective.base_validity,
        sb,
        reduced_costs,
        &effective_fixings,
    ) else {
        return;
    };
    let should_replace = st
        .root
        .warm
        .reduced_costs
        .as_ref()
        .is_none_or(|cur| table.raw_lp_lb() >= cur.raw_lp_lb());
    if should_replace {
        st.root.warm.reduced_costs = Some(table);
        apply_root_reduced_cost_fixings(spec, st);
    }
}

pub(crate) fn apply_root_reduced_cost_fixings(spec: &solve::LevelSpec, st: &mut LevelState) {
    let cfg = &spec.execution.cfg;
    if cfg.relaxation.cuts.policy.root_fixing.is_off() || cfg.runtime.certified.is_on() {
        return;
    }
    let Some(inc_obj) = st.shared.state.incumbent_objective().cloned() else {
        return;
    };
    let Some(table) = st.root.warm.reduced_costs.as_mut() else {
        return;
    };
    let new_fixings = table.derive_fixings(&inc_obj);
    if !new_fixings.is_empty() {
        st.shared.state.tree.global_fixings.extend(new_fixings);
        st.shared.cache.refresh_fixings(&st.shared.state);
    }
}

pub(crate) fn refresh_after_incumbent(spec: &solve::LevelSpec, st: &mut LevelState) {
    apply_root_reduced_cost_fixings(spec, st);
    if let Some(inc) = st.shared.state.incumbent.as_ref()
        && (st.shared.cache.incumbent.level_values.as_ref() != Some(&inc.candidate.level_values)
            || st.shared.cache.incumbent.exact_tie.as_ref() != Some(&inc.exact_tie))
    {
        let vals = st
            .shared
            .ctx
            .problems
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                st.shared
                    .ctx
                    .problems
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
        st.shared.cache.incumbent.level_values = Some(inc.candidate.level_values.clone());
        st.shared.cache.incumbent.exact_tie = Some(inc.exact_tie.clone());
        st.shared.cache.incumbent.values = Some(Arc::new(vals));
    }
}

pub(crate) fn bound_closes_incumbent(
    ctx: &state::LevelContext,
    bound: &number::Rational,
    inc: &number::Rational,
) -> bool {
    match ctx.objective.cutoff_config.position {
        level::Position::Earlier => bound >= inc,
        level::Position::Last => {
            bound > inc || (bound == inc && ctx.problems.problem.tie().entries().is_empty())
        }
    }
}

pub(crate) fn assemble_result(
    _spec: &solve::LevelSpec,
    st: &mut LevelState,
    stop_reason: solve::StopReason,
) -> solve::LevelResult {
    let inc = st.shared.state.incumbent.clone();
    let verdict = match stop_reason {
        solve::StopReason::Completed => {
            if st.root.status.verified_ray.is_some() && inc.is_some() {
                solve::LevelVerdict::Unbounded
            } else if inc.is_some() {
                solve::LevelVerdict::Optimal
            } else if st.root.status.verified_ray.is_some() {
                solve::LevelVerdict::InfeasibleOrUnbounded
            } else {
                solve::LevelVerdict::Infeasible
            }
        }
        solve::StopReason::WorkLimit
        | solve::StopReason::MemoryLimit
        | solve::StopReason::Cancelled => {
            if inc.is_some() {
                solve::LevelVerdict::Feasible
            } else {
                solve::LevelVerdict::Unknown
            }
        }
    };
    let dual_bound = if verdict == solve::LevelVerdict::Optimal {
        inc.as_ref().map(|i| i.candidate.active_value.clone())
    } else if st.root.status.relaxation_status == RelaxationBoundedness::Unbounded {
        None
    } else {
        st.shared
            .state
            .tree
            .node_store
            .global_lower_bound()
            .or_else(|| st.shared.state.metrics.dual_bound().cloned())
    };

    let mut res = solve::LevelResult::new(verdict, stop_reason, st.shared.state.metrics.clone());
    res.witnesses.incumbent = inc;
    res.witnesses.dual_bound = dual_bound;
    res.witnesses.ray = st.root.status.verified_ray.clone();
    res.witnesses.warm_start.basis = st.root.warm.basis.clone();
    res.witnesses.warm_start.crossover = st.root.warm.crossover;
    populate_optimal_face_fixings(st, &mut res);

    res
}

pub(crate) fn populate_optimal_face_fixings(st: &LevelState, res: &mut solve::LevelResult) {
    if res.verdict == solve::LevelVerdict::Optimal
        && st.shared.ctx.problems.postsolve.is_identity()
        && let (Some(inc), Some(rc_table)) = (
            res.witnesses.incumbent.as_ref(),
            st.root.warm.reduced_costs.as_ref(),
        )
    {
        res.witnesses.warm_start.optimal_face_fixings =
            rc_table.exact_zero_gap_fixings(&inc.candidate.active_value);
    }
}

#[cfg(feature = "vipr")]
pub(crate) fn finalize_with_vipr(
    _spec: &solve::LevelSpec,
    st: &mut LevelState,
    mut res: solve::LevelResult,
) -> Result<solve::LevelResult, solve::SolveError> {
    if let Some(rec) = &mut st.proof.recorder {
        let inc_vals = res
            .witnesses
            .incumbent
            .as_ref()
            .map(|i| i.candidate.values.clone());
        let inc_obj = res
            .witnesses
            .incumbent
            .as_ref()
            .map(|i| i.candidate.active_value.clone());

        if st.root.status.relaxation_status != RelaxationBoundedness::Unbounded {
            let open_leaves = rec.open_leaf_ids();
            if res.stop_reason == solve::StopReason::Completed {
                if open_leaves.as_slice() == [store::NodeId::ROOT]
                    && res.verdict != solve::LevelVerdict::Infeasible
                    && let Some(ref root_claim) = st.proof.root_claim
                {
                    rec.record_leaf(store::NodeId::ROOT, root_claim.clone())?;
                } else {
                    if let Some(obj) = inc_obj.as_ref() {
                        let _ = rec.assume_gridded_cutoff(obj)?;
                    }
                    for nid in open_leaves {
                        let _ = leaf::derive_exact_leaf_into_dag(
                            rec,
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            nid,
                            vipr::CutoffUsage::Allowed,
                        )?;
                    }
                }
                if !rec.open_leaf_ids().is_empty() {
                    return Err(solve::SolveError::Invariant(invariant::Error::new(
                        &"milp_mip::solve::vipr::open_leaves_on_completed",
                    )));
                }
                emit_vipr_into_result(rec, inc_vals.as_deref(), inc_obj.as_ref(), None, &mut res)?;
                return Ok(res);
            }

            if res.stop_reason != solve::StopReason::Cancelled
                && !open_leaves.is_empty()
                && open_leaves.len() <= 256
            {
                if let Some(obj) = inc_obj.as_ref() {
                    let _ = rec.assume_gridded_cutoff(obj)?;
                }
                for nid in open_leaves {
                    match leaf::derive_exact_leaf_into_dag(
                        rec,
                        &st.shared.ctx.problems.problem,
                        st.shared.ctx.objective.active_level,
                        nid,
                        vipr::CutoffUsage::Allowed,
                    ) {
                        Ok(_) => {}
                        Err(vipr::ViprError::NonCertifiableLeafLp(_)) => break,
                        Err(err) => return Err(err.into()),
                    }
                }
            }
            emit_vipr_into_result(
                rec,
                inc_vals.as_deref(),
                inc_obj.as_ref(),
                st.proof.root_claim.as_ref(),
                &mut res,
            )?;
            return Ok(res);
        }

        emit_vipr_into_result(rec, inc_vals.as_deref(), inc_obj.as_ref(), None, &mut res)?;
    }

    Ok(res)
}

#[cfg(not(feature = "vipr"))]
pub(crate) fn finalize_with_vipr(
    _spec: &solve::LevelSpec,
    _st: &mut LevelState,
    res: solve::LevelResult,
) -> Result<solve::LevelResult, solve::SolveError> {
    Ok(res)
}

pub(crate) fn run_initial_presolve(
    spec: &solve::LevelSpec,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&clock::CancelToken>,
) -> Result<
    (
        Arc<problem::MipProblem>,
        Arc<postsolve::Postsolve>,
        structure::Structure,
        bool,
    ),
    solve::SolveError,
> {
    let cfg = &spec.execution.cfg;
    let problem = &spec.input.problem;
    if cfg.relaxation.presolve.enabled.is_off() || cfg.runtime.certified.is_on() {
        return Ok((
            Arc::clone(problem),
            Arc::new(postsolve::Postsolve::identity()),
            structure::Structure::new(),
            false,
        ));
    }

    let pset = cfg.relaxation.presolve.to_presolve_settings()?;
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let mut limit_frame =
        work_clock.push_frame(cfg.control.work.work_limit.unwrap_or(u64::MAX / 2));
    let mut sched = presolve_sched::PresolveScheduler::new(limit_frame.clock_mut(), cancel_atom);
    let no_hold = primal::NoHold::new();
    let acceptance = if problem.families().is_empty() {
        acceptor::Acceptance::Every
    } else {
        acceptor::Acceptance::Refusing
    };
    match primal::Presolve::run_scheduled(problem, pset, &no_hold, acceptance, &mut sched) {
        presolve_outcome::Outcome::Infeasible(_) => Ok((
            Arc::clone(problem),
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
                Arc::clone(problem),
                Arc::new(postsolve::Postsolve::identity()),
                structure::Structure::new(),
                false,
            ))
        }
    }
}

pub(crate) fn is_gap_closed(st: &LevelState) -> bool {
    if st.root.status.relaxation_status == RelaxationBoundedness::Unbounded {
        return false;
    }
    let Some(inc) = st.shared.state.incumbent_objective() else {
        return false;
    };
    let Some(lb) = st
        .shared
        .state
        .tree
        .node_store
        .global_lower_bound()
        .or_else(|| st.shared.state.metrics.dual_bound().cloned())
    else {
        return false;
    };
    match st.shared.ctx.objective.cutoff_config.position {
        level::Position::Earlier => lb >= *inc,
        level::Position::Last => {
            lb > *inc || (lb == *inc && st.shared.ctx.problems.problem.tie().entries().is_empty())
        }
    }
}

pub(crate) fn remaining_single_work(
    spec: &solve::LevelSpec,
    st: &LevelState,
    unflushed_raw: u64,
) -> Option<u64> {
    spec.execution.cfg.control.work.work_limit.map(|lim| {
        lim.saturating_sub(
            st.shared
                .state
                .metrics
                .total_raw()
                .saturating_add(unflushed_raw),
        )
    })
}

pub(crate) fn work_limit_reached(spec: &solve::LevelSpec, st: &LevelState) -> bool {
    spec.execution
        .cfg
        .control
        .work
        .work_limit
        .is_some_and(|limit| st.shared.state.metrics.total_raw() >= limit)
}

pub(crate) fn emit_progress(
    spec: &solve::LevelSpec,
    st: &mut LevelState,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) {
    let Some(obs) = runtime.observer.as_deref_mut() else {
        return;
    };
    let work_units = runtime
        .prior_work
        .saturating_add(st.shared.state.metrics.total_raw());
    if let Some(inc) = st.shared.state.incumbent_objective()
        && st.root.observers.last_observed_inc.as_ref() != Some(inc)
    {
        st.root.observers.last_observed_inc = Some(inc.clone());
        obs.on_event(&solve::ProgressEvent::Incumbent {
            level: spec.input.active_level,
            objective: inc.clone(),
            work_units,
        });
    }
    if st.root.status.relaxation_status != RelaxationBoundedness::Unbounded
        && let Some(bound) = st.shared.state.metrics.dual_bound()
        && st.root.observers.last_observed_bound.as_ref() != Some(bound)
    {
        st.root.observers.last_observed_bound = Some(bound.clone());
        obs.on_event(&solve::ProgressEvent::Bound {
            level: spec.input.active_level,
            bound: bound.clone(),
            work_units,
        });
    }
}
