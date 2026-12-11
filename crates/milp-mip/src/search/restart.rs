//! Deterministic fixed-coordinate restart evaluation and escalated re-presolve.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;

use crate::branch::{reduced_costs, state, store, trail};
use crate::cert;
use crate::cuts::pool;
use crate::heur;
use crate::kernel::{metrics, model, structure, trail as kernel_trail};
use crate::lp_bridge::basis;
use crate::policy;
use crate::presolve::{self, postsolve, record as presolve_record};
use crate::search;
use crate::search::{barrier, commit, coordinator};

/// Deterministic decision evaluated at epoch barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestartDecision {
    None,
    CleanFrontier,
    RestartRoot,
}

/// Evaluates deterministic restart triggers without consulting wall clocks or remaining budgets.
pub(crate) fn evaluate_restart(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    global_metrics: &metrics::Metrics,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
    initial_dual: Option<&number::Rational>,
) -> RestartDecision {
    if mip_policy.execution.restart_rule == policy::RestartRule::Off
        || mip_policy.cert.mode == policy::CertifiedMode::Vipr
        || coord.frontier.is_empty()
    {
        return RestartDecision::None;
    }
    if restarts_done >= mip_policy.search.epoch.restarts_max.get() {
        return RestartDecision::None;
    }

    let lp_work_since = global_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_sub(coord.node_lp_at_restart);

    let prob = &ctx.problems.problem;
    let eq_pm = eq_row_ratio_pm(prob);
    let sqrt_scale = u64::from(mip_policy.search.epoch.restart_sqrt_scale_per_mille.get());
    let cols_sqrt = integer_sqrt(prob.columns().len() as u64).max(1);
    let min_work_sub = clock::DetClock::work_units_to_sub_ticks(
        cols_sqrt.saturating_mul(sqrt_scale).saturating_mul(8),
    );
    if lp_work_since < min_work_sub {
        return RestartDecision::None;
    }

    let total_valid_fixings = coord
        .global_fixings
        .active_slice(ctx.objective.active_level, None)
        .len();
    let valid_fixings = total_valid_fixings.saturating_sub(coord.fixings_at_restart);
    let total_cols = prob.columns().len().max(1);
    let fixing_ratio_pm =
        u32::try_from(valid_fixings.saturating_mul(1_000) / total_cols).unwrap_or(1_000);

    let par_pol = &mip_policy.search.par_root;
    let high_fixings = fixing_ratio_pm >= par_pol.restart_fixing_ratio_per_mille.get()
        || (fixing_ratio_pm >= par_pol.restart_fixing_minor_per_mille.get()
            && valid_fixings >= par_pol.restart_fixing_minor_offset.get() as usize);
    let eq_triggered =
        eq_pm >= mip_policy.search.epoch.restart_eq_ratio_per_mille.get() && valid_fixings > 0;

    let progress_pm = mip_policy.search.epoch.restart_progress_per_mille.get();
    let dual_progress_met = match (initial_dual, &coord.best_dual_bound, &coord.incumbent) {
        (Some(d0), Some(d_cur), Some(inc)) if *d_cur > *d0 && inc.point.objective > *d0 => {
            let closed = d_cur - d0;
            let span = &inc.point.objective - d0;
            closed * number::Rational::from(1_000_i64)
                >= span * number::Rational::from(i64::from(progress_pm))
        }
        (Some(d0), Some(d_cur), None) if *d_cur > *d0 && *d0 != number::Rational::zero() => {
            let denom = d0.abs().max(number::Rational::one());
            let closed = d_cur - d0;
            closed * number::Rational::from(1_000_i64)
                >= denom * number::Rational::from(i64::from(progress_pm))
        }
        _ => false,
    };

    if high_fixings && valid_fixings > 0 && (dual_progress_met || fixing_ratio_pm >= progress_pm) {
        RestartDecision::RestartRoot
    } else if (high_fixings || eq_triggered) && valid_fixings > 0 {
        RestartDecision::CleanFrontier
    } else {
        RestartDecision::None
    }
}

/// Runs presolve bounded by remaining global/level work limits and merges work into `global_clock`.
pub(crate) fn run_bounded_presolve(
    problem: &problem::Problem,
    presolve_pol: policy::PresolvePolicy,
    acceptance: space::Acceptance,
    mip_policy: &policy::MipPolicy,
    clocks: (&mut clock::GlobalClock, &mut clock::DetClock),
    cancel: Option<&clock::CancelToken>,
) -> Result<(presolve_record::Outcome, u64), search::SearchError> {
    let (global_clock, pre_clk) = clocks;
    let t_pre = pre_clk.spent_sub_ticks();
    let out = if let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock) {
        let mut frame = pre_clk.push_frame_sub_ticks(rem);
        let res = presolve::Presolve::run(
            problem,
            presolve_pol,
            acceptance,
            None,
            cancel,
            frame.clock_mut(),
        )?;
        let _ = frame.finish();
        res
    } else {
        presolve::Presolve::run(problem, presolve_pol, acceptance, None, cancel, pre_clk)?
    };
    let spent = pre_clk.spent_sub_ticks().saturating_sub(t_pre);
    let delta = pre_clk.take_delta();
    global_clock.merge_deltas([delta]);

    Ok((out, spent))
}

enum ExecuteRestartOutcome {
    Restarted {
        ctx: Arc<state::LevelContext>,
        orig_fixings: Vec<reduced_costs::GlobalFixing>,
    },
    Infeasible,
    Skipped,
}

/// Applies committed global fixings onto original problem bounds and re-runs presolve with
/// optional effort escalation while conserving incumbents and valid cuts/clauses.
fn execute_restart(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<ExecuteRestartOutcome, search::SearchError> {
    let cur_fixings = coord
        .global_fixings
        .active_slice(ctx.objective.active_level, None);
    let mut all_orig_fixings = coord.orig_fixings.clone();
    let mut mapped_any = false;
    for fix in &cur_fixings {
        if let Some(orig_col) = ctx.problems.postsolve.unmerged_original_column(fix.column) {
            all_orig_fixings.push(reduced_costs::GlobalFixing::new(
                orig_col,
                fix.side,
                fix.value,
                fix.validity,
            ));
            mapped_any = true;
        }
    }
    if !mapped_any {
        return Ok(ExecuteRestartOutcome::Skipped);
    }

    let tightened_prob = match tighten_original_with_fixings(
        &ctx.problems.original_problem,
        &all_orig_fixings,
        mip_policy.search.epoch.binary_bound_clamp.is_on(),
    ) {
        TightenOutcome::Tightened(p) => p,
        TightenOutcome::Infeasible => return Ok(ExecuteRestartOutcome::Infeasible),
        TightenOutcome::Error => return Ok(ExecuteRestartOutcome::Skipped),
    };

    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut presolve_pol = mip_policy.presolve;
    if mip_policy.search.epoch.restart_presolve_escalation.is_on() {
        let doubled = presolve_pol.rounds.get().saturating_mul(2).max(1);
        presolve_pol.rounds = policy::PositiveCount::const_new(doubled);
        presolve_pol.strengthen = policy::Switch::On;
    }

    let acceptance = if tightened_prob.families().is_empty() {
        space::Acceptance::Every
    } else {
        space::Acceptance::Refusing
    };
    let (presolve_out, spent_pre) = run_bounded_presolve(
        &tightened_prob,
        presolve_pol,
        acceptance,
        mip_policy,
        (global_clock, &mut clk),
        cancel,
    )?;
    global_metrics.record_phase(metrics::Phase::Presolve, spent_pre);

    match presolve_out {
        presolve_record::Outcome::Infeasible { .. } => Ok(ExecuteRestartOutcome::Infeasible),
        presolve_record::Outcome::Reduced(reduced) => {
            let next_ctx = build_restarted_ctx(
                Arc::new(reduced.problem),
                Arc::clone(&ctx.problems.original_problem),
                reduced.postsolve,
                reduced.structure,
                ctx.objective.active_slot,
            )?;
            record_restart_bookkeeping(coord, global_metrics);
            Ok(ExecuteRestartOutcome::Restarted {
                ctx: Arc::new(next_ctx),
                orig_fixings: all_orig_fixings,
            })
        }
        presolve_record::Outcome::Stopped(stopped) => {
            let next_ctx = build_restarted_ctx(
                Arc::new(stopped.partial.problem),
                Arc::clone(&ctx.problems.original_problem),
                stopped.partial.postsolve,
                stopped.partial.structure,
                ctx.objective.active_slot,
            )?;
            record_restart_bookkeeping(coord, global_metrics);
            Ok(ExecuteRestartOutcome::Restarted {
                ctx: Arc::new(next_ctx),
                orig_fixings: all_orig_fixings,
            })
        }
        presolve_record::Outcome::Unchanged {
            postsolve: ps,
            structure: st,
            ..
        } => {
            let next_ctx = build_restarted_ctx(
                Arc::new(*tightened_prob),
                Arc::clone(&ctx.problems.original_problem),
                *ps,
                *st,
                ctx.objective.active_slot,
            )?;
            record_restart_bookkeeping(coord, global_metrics);
            Ok(ExecuteRestartOutcome::Restarted {
                ctx: Arc::new(next_ctx),
                orig_fixings: all_orig_fixings,
            })
        }
    }
}

fn record_restart_bookkeeping(
    coord: &mut commit::CoordinatorState,
    global_metrics: &mut metrics::Metrics,
) {
    coord.generation = coord.generation.saturating_add(1);
    coord.nodes_processed_at_restart = global_metrics.nodes_processed();
    coord.node_lp_at_restart = global_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let restart_delta = metrics::MetricsDelta {
        restarts: 1,
        ..metrics::MetricsDelta::new()
    };
    global_metrics.merge_delta(&restart_delta);
    coord
        .node_allocator
        .reset_epoch(u32::try_from(coord.generation).unwrap_or(u32::MAX), 1);
}

fn build_restarted_ctx(
    problem_arc: Arc<problem::Problem>,
    orig_arc: Arc<problem::Problem>,
    ps: postsolve::Postsolve,
    st: structure::Structure,
    active_slot: usize,
) -> Result<state::LevelContext, search::SearchError> {
    let km = Arc::new(model::Model::from_problem(&problem_arc)?);
    let bundle = state::ProblemBundle::new(problem_arc, orig_arc, km, Arc::new(st), Arc::new(ps));
    Ok(state::LevelContext::new(bundle, active_slot, None))
}

enum TightenOutcome {
    Tightened(Box<problem::Problem>),
    Infeasible,
    Error,
}

fn tighten_original_with_fixings(
    orig: &problem::Problem,
    fixings: &[reduced_costs::GlobalFixing],
    clamp_binary: bool,
) -> TightenOutcome {
    let mut cols: Vec<problem::column::Column> = orig.columns().iter().map(|(_, c)| *c).collect();
    for fix in fixings {
        let Some(col) = cols.get_mut(fix.column.slot()) else {
            continue;
        };
        let mut lo_side = col.lower();
        let mut hi_side = col.upper();
        match fix.side {
            domain::Side::Lower => {
                let next_lo = lo_side.finite().map_or(fix.value, |cur| cur.max(fix.value));
                lo_side = problem::column::Side::Finite(next_lo);
            }
            domain::Side::Upper => {
                let next_hi = hi_side.finite().map_or(fix.value, |cur| cur.min(fix.value));
                hi_side = problem::column::Side::Finite(next_hi);
            }
        }
        if clamp_binary
            && col.integrality() == problem::column::Integrality::Integer
            && col.is_binary()
        {
            if let problem::column::Side::Finite(v) = lo_side {
                lo_side = problem::column::Side::Finite(v.max(0));
            }
            if let problem::column::Side::Finite(v) = hi_side {
                hi_side = problem::column::Side::Finite(v.min(1));
            }
        }
        if let (problem::column::Side::Finite(lo), problem::column::Side::Finite(hi)) =
            (lo_side, hi_side)
            && lo > hi
        {
            return TightenOutcome::Infeasible;
        }
        let Ok(next_col) = problem::column::Column::sided(lo_side, hi_side, col.integrality())
        else {
            return TightenOutcome::Error;
        };
        *col = next_col;
    }

    let constraints: Vec<problem::constraint::Constraint> =
        orig.constraints().iter().map(|(_, c)| c.clone()).collect();
    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(constraints),
        orig.objectives().clone(),
        orig.tie().clone(),
        orig.priorities().clone(),
        orig.annotations().clone(),
    );
    let Ok(keyed) = base.keyed(orig.keys().clone()) else {
        return TightenOutcome::Error;
    };
    let Ok(with_fam) = keyed.with_families(orig.families().clone()) else {
        return TightenOutcome::Error;
    };
    let rebuilt = if let Some(rescale) = orig.rescale() {
        with_fam.with_rescale(rescale.clone())
    } else {
        with_fam
    };

    TightenOutcome::Tightened(Box::new(rebuilt))
}

fn eq_row_ratio_pm(problem: &problem::Problem) -> u32 {
    let total = problem.constraints().len().max(1);
    let eq = problem
        .constraints()
        .linear()
        .filter(|(_, lin)| lin.bounds().0.is_some() && lin.bounds().0 == lin.bounds().1)
        .count();

    u32::try_from(eq.saturating_mul(1_000) / total).unwrap_or(1_000)
}

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n / 2;
    loop {
        let next = (x + n / x) / 2;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Applies a global fixing restart cleanly across coordinator frontier and barrier worker slots.
pub(crate) fn apply_root_restart(
    coord: &mut commit::CoordinatorState,
    ctx_arc: &mut Arc<state::LevelContext>,
    barrier_runner: &mut barrier::BarrierRunner,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clocks: (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Result<Option<bool>, search::SearchError> {
    let (global_clock, global_metrics) = clocks;
    match execute_restart(
        coord,
        ctx_arc,
        mip_policy,
        cancel,
        global_clock,
        global_metrics,
    )? {
        ExecuteRestartOutcome::Infeasible => Ok(Some(false)),
        ExecuteRestartOutcome::Skipped => Ok(None),
        ExecuteRestartOutcome::Restarted {
            ctx: new_ctx,
            orig_fixings,
        } => {
            *ctx_arc = new_ctx;
            let mut restarted_frontier =
                store::FrontierQueue::new(mip_policy.branch.node_selection);
            restarted_frontier.set_incumbent_present(if coord.incumbent.is_some() {
                policy::Switch::On
            } else {
                policy::Switch::Off
            });
            let mut r_node =
                store::StoredNode::root(coord.node_allocator.next_id(), coord.generation);
            r_node.bound.lower = coord.best_dual_bound.clone();
            restarted_frontier.push(r_node);
            coord.frontier = restarted_frontier;
            coord.global_fixings = reduced_costs::GlobalFixingTable::new();
            coord.orig_fixings = orig_fixings;
            coord.cut_pool = Arc::new(pool::CutPool::with_capacity(
                usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
            ));
            coord.pool_rev = coord.pool_rev.saturating_add(1);
            coord.conflict_store = Arc::new(crate::kernel::conflict::ConflictStore::from_policy(
                &mip_policy.kernel,
            ));
            coord.clauses_rev = coord.clauses_rev.saturating_add(1);
            coord.pseudocost_table =
                Arc::new(crate::branch::PseudocostTable::new(0x9e37_79b9_7f4a_7c15));
            coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
            coord.pseudocosts = crate::branch::pseudocost::PendingPseudocostUpdates::new();
            coord.incumbent_kernel_pool.clear();
            if let Some(crushed) = coord
                .incumbent
                .as_ref()
                .and_then(|inc| commit::crush_incumbent_for_pool(ctx_arc, inc))
            {
                let _ =
                    commit::push_incumbent_kernel_pool(&mut coord.incumbent_kernel_pool, crushed);
            }
            coord.incumbent_rev = coord.incumbent_rev.saturating_add(1);
            coord.paused_tasks.clear();
            coord.last_primals = None;
            coord.last_frac_snapshot = None;
            coord.last_frac_snapshot_rev = 0;
            coord.last_rens_frac_snapshot_rev = 0;
            coord.fixings_at_restart = 0;
            barrier_runner.rebuild_slots(
                ctx_arc,
                mip_policy,
                u32::try_from(coord.generation).unwrap_or(u32::MAX),
            )?;

            Ok(Some(true))
        }
    }
}

/// Applies a clean-frontier mid-tree restart: preserves cuts, clauses, pseudocosts, global
/// fixings, incumbent pool, and worker LP bases while rebuilding only the open frontier around a
/// root node carrying accumulated active global fixings.
pub(crate) fn apply_clean_frontier_restart(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    root_basis: Option<&basis::BasisState>,
    mip_policy: &policy::MipPolicy,
    global_metrics: &mut metrics::Metrics,
) -> Option<bool> {
    let active_fixings = coord
        .global_fixings
        .active_slice(ctx.objective.active_level, None);
    if active_fixings.is_empty() {
        return None;
    }

    let mut boxes: Vec<kernel_trail::ColBox> = ctx
        .problems
        .kernel_model
        .columns()
        .iter()
        .map(|spec| kernel_trail::ColBox::from_spec(*spec))
        .collect();
    let mut deltas = Vec::with_capacity(active_fixings.len());
    for fix in &active_fixings {
        if let Some(cbox) = boxes.get_mut(fix.column.slot()) {
            match cbox.tighten(fix.side, fix.value) {
                kernel_trail::TightenBoxOutcome::Tightened { next, .. } => {
                    *cbox = next;
                }
                kernel_trail::TightenBoxOutcome::Conflict => {
                    return Some(false);
                }
                kernel_trail::TightenBoxOutcome::Unchanged => {}
            }
        }
        deltas.push(trail::PendingBoundDelta::new(
            fix.column,
            fix.side,
            fix.value,
            trail::BoxOrigin::Exact,
        ));
    }

    record_restart_bookkeeping(coord, global_metrics);
    coord.fixings_at_restart = active_fixings.len();

    let mut restarted_frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    restarted_frontier.set_incumbent_present(if coord.incumbent.is_some() {
        policy::Switch::On
    } else {
        policy::Switch::Off
    });
    let mut r_node = store::StoredNode::root(coord.node_allocator.next_id(), coord.generation);
    r_node.bound.lower = coord.best_dual_bound.clone();
    r_node.payload.deltas = deltas;
    r_node.payload.basis = root_basis.cloned();
    restarted_frontier.push(r_node);

    coord.frontier = restarted_frontier;
    coord.paused_tasks.clear();
    coord.last_frac_snapshot = None;

    Some(true)
}

/// Builds a [`state::LevelContext`] from reduced problem, postsolve, and structure tables.
pub(crate) fn build_level_ctx(
    problem_arc: Arc<problem::Problem>,
    orig_arc: Arc<problem::Problem>,
    ps: postsolve::Postsolve,
    st: structure::Structure,
    active_slot: usize,
) -> Result<state::LevelContext, search::SearchError> {
    let km = Arc::new(model::Model::from_problem(&problem_arc)?);
    let bundle = state::ProblemBundle::new(problem_arc, orig_arc, km, Arc::new(st), Arc::new(ps));
    Ok(state::LevelContext::new(bundle, active_slot, None))
}

/// Constructs an unsettled early stop [`coordinator::SingleLevelResult`] without running Node 0.
pub(crate) fn finalize_early_result(
    active_level: problem::objective::LevelId,
    status: search::SolveStatus,
    input: coordinator::SingleLevelInput,
    heur_ledger: heur::HeuristicLedger,
    global_metrics: metrics::Metrics,
    global_clock: &clock::GlobalClock,
    is_vipr: bool,
) -> coordinator::SingleLevelResult {
    coordinator::SingleLevelResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 0,
            work_spent_sub_ticks: global_clock.level_sub_ticks(),
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: None,
        optimality: None,
        final_basis: input.clone_state.carried_basis,
        surviving_cuts: input.clone_state.carried_cuts,
        surviving_clauses: input.clone_state.carried_clauses,
        surviving_fixings: input.clone_state.carried_fixings,
        surviving_pseudocosts: input.clone_state.carried_pseudocosts,
        heuristics: heur_ledger,
        metrics: global_metrics,
        cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
        cumulative_stats: global_clock.cumulative_stats(),
        vipr_status: if is_vipr {
            cert::ViprStatus::NotProven
        } else {
            cert::ViprStatus::NotRequested
        },
        #[cfg(feature = "vipr")]
        vipr_proof: None,
        root_postsolve: None,
        root_reduced_costs: None,
        cached_reduced: None,
    }
}

/// Controls whether reduced-space search tables (`CutPool`, `ConflictStore`, `PseudocostTable`,
/// `GlobalFixing`, and `BasisState`) are retained or discarded upon finalizing a single-level solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableRetention {
    /// Retain tables in the active working/reduced coordinate space across quantum slices.
    PreserveWorkingSpace,
    /// Retain tables only when `postsolve.is_identity()` (cross-level transition into original space).
    OnlyWhenIdentity,
}

/// Emits an early root VIPR 1.0 proof claim into `rec` (`Infeasible` or `Optimal` at Node 0).
#[cfg(feature = "vipr")]
pub(crate) fn emit_root_vipr_claim(
    rec: &mut cert::ViprRecorder,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    incumbent: Option<&search::IncumbentRecord>,
) -> Result<(Option<cert::EmittedProof>, cert::ViprStatus), search::SearchError> {
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let claim = cert::leaf::derive_exact_root_claim_into_dag(
        rec.dag_mut(),
        prob,
        active_level,
        &mip_policy.lp_bridge,
        None,
        &mut clk,
    )?;
    let inc_vals = incumbent.map(|i| i.point.values.as_slice());
    let inc_act = incumbent.map(|i| &i.point.objective);
    let emitted = rec.finish_and_emit(inc_vals, inc_act, Some(&claim))?;
    let status = if emitted.proven {
        cert::ViprStatus::Certified
    } else {
        cert::ViprStatus::NotProven
    };

    Ok((Some(emitted), status))
}

/// Closes any open frontier/dominated leaves recorded in `rec` and emits the tree VIPR 1.0 proof.
#[cfg(feature = "vipr")]
pub(crate) fn finalize_tree_vipr(
    rec: &mut cert::ViprRecorder,
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    final_status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
) -> Result<(Option<cert::EmittedProof>, cert::ViprStatus), search::SearchError> {
    if !matches!(
        final_status,
        search::SolveStatus::Optimal | search::SolveStatus::Infeasible
    ) {
        return Ok((None, cert::ViprStatus::NotProven));
    }

    for open_id in rec.open_leaf_ids() {
        if let Some(active_bounds) = rec.node_bounds(open_id).cloned() {
            let mut leaf_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let claim = cert::leaf::derive_exact_leaf_with_hint_into_dag(
                rec.dag_mut(),
                prob,
                &active_bounds,
                active_level,
                &mip_policy.lp_bridge,
                None,
                &mut leaf_clk,
            )?;
            rec.record_leaf(open_id, claim)?;
        }
    }

    let inc_vals = incumbent.map(|i| i.point.values.as_slice());
    let inc_act = incumbent.map(|i| &i.point.objective);
    let emitted = rec.finish_and_emit(inc_vals, inc_act, None)?;
    let status = if emitted.proven {
        cert::ViprStatus::Certified
    } else {
        cert::ViprStatus::NotProven
    };

    Ok((Some(emitted), status))
}

/// Bundles post-loop finalization inputs building [`coordinator::SingleLevelResult`].
pub(crate) struct TreeFinalizeInput<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    #[cfg(feature = "vipr")]
    pub(crate) prob: &'a problem::Problem,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) root_postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) proved_infeasible: bool,
    pub(crate) stop_reason: Option<clock::StopReason>,
    #[cfg(not(feature = "vipr"))]
    pub(crate) is_vipr: bool,
    pub(crate) table_retention: TableRetention,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Polishes final incumbent, builds optimality/VIPR witnesses, and constructs [`coordinator::SingleLevelResult`].
pub(crate) fn finalize_tree_search(
    input: TreeFinalizeInput<'_>,
    mut coord: commit::CoordinatorState,
    mut global_clock: clock::GlobalClock,
    mut global_metrics: metrics::Metrics,
    mut heur_ledger: heur::HeuristicLedger,
    #[cfg(feature = "vipr")] vipr_recorder: Option<&mut cert::ViprRecorder>,
    observer: &mut dyn search::SearchObserver,
) -> Result<coordinator::SingleLevelResult, search::SearchError> {
    let polished_inc = commit::maybe_run_polish(commit::PolishCallContext {
        ctx: input.ctx,
        mip_policy: input.mip_policy,
        current_incumbent: coord.incumbent.take(),
        held_limits: &coord.held_limits,
        best_dual: coord.best_dual_bound.as_ref(),
        global_metrics: &mut global_metrics,
        solutions_found: coord.solutions_found,
        global_clock: &mut global_clock,
        heur_ledger: &mut heur_ledger,
        cancel: input.cancel,
        observer,
    });

    let final_status = if input.proved_infeasible {
        search::SolveStatus::Infeasible
    } else if let Some(reason) = input.stop_reason {
        commit::strict_anytime_stop_status(polished_inc.as_ref(), reason)
    } else if polished_inc.is_some() {
        search::SolveStatus::Optimal
    } else {
        search::SolveStatus::Infeasible
    };

    let opt_witness = if final_status == search::SolveStatus::Optimal
        && let Some(ref inc) = polished_inc
    {
        commit::build_opt_witness(
            &input.ctx.problems.original_problem,
            inc,
            input.active_level,
        )
    } else {
        None
    };

    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = match vipr_recorder {
        Some(rec) => finalize_tree_vipr(
            rec,
            input.prob,
            input.active_level,
            input.mip_policy,
            final_status,
            polished_inc.as_ref(),
        )?,
        None => (None, cert::ViprStatus::NotRequested),
    };
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if input.is_vipr {
        cert::ViprStatus::NotProven
    } else {
        cert::ViprStatus::NotRequested
    };

    let best_inc_val = polished_inc.as_ref().map(|i| i.point.objective.clone());
    let final_dual = if final_status == search::SolveStatus::Optimal {
        best_inc_val.clone().or(coord.best_dual_bound)
    } else {
        coord.best_dual_bound
    };

    let keep_reduced = match input.table_retention {
        TableRetention::PreserveWorkingSpace => true,
        TableRetention::OnlyWhenIdentity => input.ctx.problems.postsolve.is_identity(),
    };
    let cached_reduced = Some(coordinator::CachedReducedState {
        ctx: Arc::clone(input.ctx),
        pseudocost_table: keep_reduced.then_some(coord.pseudocost_table),
        orig_fixings: if keep_reduced {
            coord.orig_fixings
        } else {
            Vec::new()
        },
    });
    let (final_basis, surviving_cuts, surviving_clauses, surviving_fixings, surviving_pseudocosts) =
        if keep_reduced {
            (
                input.root_basis,
                Arc::unwrap_or_clone(coord.cut_pool),
                Arc::unwrap_or_clone(coord.conflict_store),
                coord.global_fixings.active_slice(input.active_level, None),
                Some(coord.pseudocosts),
            )
        } else {
            (
                None,
                pool::CutPool::with_capacity(0),
                crate::kernel::conflict::ConflictStore::with_limits(1, 1),
                Vec::new(),
                None,
            )
        };

    Ok(coordinator::SingleLevelResult {
        outcome: search::LevelOutcome {
            level: input.active_level,
            status: final_status,
            best_dual_bound: final_dual,
            best_incumbent: best_inc_val,
            hold_state: search::HoldState::None,
            nodes_explored: global_metrics.nodes_processed().max(1),
            work_spent_sub_ticks: global_clock.level_sub_ticks(),
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: polished_inc,
        ray: None,
        optimality: opt_witness,
        final_basis,
        surviving_cuts,
        surviving_clauses,
        surviving_fixings,
        surviving_pseudocosts,
        heuristics: heur_ledger,
        metrics: global_metrics,
        cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
        cumulative_stats: global_clock.cumulative_stats(),
        vipr_status,
        #[cfg(feature = "vipr")]
        vipr_proof,
        root_postsolve: input.root_postsolve,
        root_reduced_costs: input.root_reduced_costs,
        cached_reduced,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem, space};
    use milp_exact::number;

    use crate::branch::{reduced_costs, state, store};
    use crate::cuts::{cut, pool};
    use crate::heur;
    use crate::kernel::metrics;
    use crate::policy;
    use crate::search::{self, commit};

    #[test]
    fn clean_frontier_restart_preserves_tables_and_requires_high_or_eq_fixings() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
            x0,
            domain::Side::Lower,
            1,
            ctx.problems.problem.validity(),
        )]);

        let mut pool = pool::CutPool::with_capacity(8);
        let cut_proof = cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        );
        let dummy_cut = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            1,
            cut_proof,
        )
        .expect("cut");
        let _ = pool.insert(dummy_cut);

        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool,
            fixings,
            incumbent: Some(search::IncumbentRecord::for_test(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                    objective: number::Rational::from(3_i64),
                    source: heur::CandidateSource::Rounding,
                    slot: policy::HeuristicSlot::GLOBAL,
                },
                vec![number::Rational::from(3_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(1_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        // Continuous sqrt(cols) DetClock interval: 2 cols -> cols_sqrt = 1, scale = 150 -> 1,200 WU.
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(600));

        // Below sqrt(cols)-scaled DetClock interval, restart must not trigger.
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(1_i64)),
            ),
            super::RestartDecision::None
        );

        m.record_phase(metrics::Phase::NodeLp, wu(600));
        // With initial_dual = 1, best_dual = 1, inc = 3 -> 0% dual progress < 300‰,
        // while fixing_ratio_pm = 500 >= 300 -> triggers RestartRoot; with higher threshold (800‰)
        // it triggers CleanFrontier.
        let mut mip_high_prog = mip;
        mip_high_prog.search.epoch.restart_progress_per_mille =
            policy::PerMille::const_clamped(800);
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip_high_prog,
                0,
                Some(&number::Rational::from(1_i64)),
            ),
            super::RestartDecision::CleanFrontier
        );

        // Closing 50% of the gap (initial_dual = 0, best_dual = 1, inc = 2) exceeds 300‰ -> RestartRoot.
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                0,
                Some(&number::Rational::from(0_i64)),
            ),
            super::RestartDecision::RestartRoot
        );

        let applied = super::apply_clean_frontier_restart(&mut coord, &ctx, None, &mip, &mut m);
        assert_eq!(applied, Some(true));
        assert_eq!(coord.cut_pool.len(), 1);
        assert_eq!(coord.fixings_at_restart, 1);
        assert_eq!(
            super::evaluate_restart(
                &coord,
                &ctx,
                &m,
                &mip,
                1,
                Some(&number::Rational::from(1_i64)),
            ),
            super::RestartDecision::None
        );
    }

    #[test]
    fn restart_work_interval_scales_smoothly_with_sqrt_cols_without_node_floor() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..100).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            vars.iter().map(|&v| (v, 1)).collect(),
            domain::Range::AtLeast(10),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        for &v in vars.iter().take(40) {
            let _ = fixings.merge_fixings(&[reduced_costs::GlobalFixing::new(
                v,
                domain::Side::Lower,
                1,
                ctx.problems.problem.validity(),
            )]);
        }
        let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(10_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });

        // 100 cols -> cols_sqrt = 10, scale = 150 -> 10 * 150 * 8 = 12_000 WU (independent of node count).
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(11_999));
        assert_eq!(
            super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None),
            super::RestartDecision::None
        );

        m.record_phase(metrics::Phase::NodeLp, wu(1));
        assert_ne!(
            super::evaluate_restart(&coord, &ctx, &m, &mip, 0, None),
            super::RestartDecision::None
        );
    }
}
