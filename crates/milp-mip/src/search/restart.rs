//! Deterministic fixed-coordinate restart evaluation and escalated re-presolve.

use std::sync::Arc;

use milp_core::{clock, domain, problem, proof, space};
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
use crate::search::{barrier, commit, coordinator, root};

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
    if !restart_allowed(coord, mip_policy, restarts_done) {
        return RestartDecision::None;
    }

    let lp_work_since = global_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_sub(coord.node_lp_at_restart);

    let prob = &ctx.problems.problem;
    let sqrt_scale = u64::from(mip_policy.search.epoch.restart_sqrt_scale_per_mille.get());
    let cols_sqrt = integer_sqrt(prob.columns().len() as u64).max(1);
    let min_work_sub = clock::DetClock::work_units_to_sub_ticks(
        cols_sqrt.saturating_mul(sqrt_scale).saturating_mul(8),
    );
    if lp_work_since < min_work_sub {
        return RestartDecision::None;
    }

    fixing_restart_decision(coord, ctx, mip_policy, initial_dual)
}

/// Whether the root should restart on entering the tree, once the root cut loop and heuristics
/// have committed their fixings: the barrier rule without its tree-work delay, since an open
/// root gap already shows the tree is needed, and with no dual progress yet to credit.
pub(crate) fn should_restart_at_tree_entry(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
) -> bool {
    restart_allowed(coord, mip_policy, restarts_done)
        && fixing_restart_decision(coord, ctx, mip_policy, None) == RestartDecision::RestartRoot
}

fn restart_allowed(
    coord: &commit::CoordinatorState,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
) -> bool {
    mip_policy.execution.restart_rule != policy::RestartRule::Off
        && mip_policy.cert.mode != policy::CertifiedMode::Vipr
        && !coord.frontier.is_empty()
        && restarts_done < mip_policy.search.epoch.restarts_max.get()
}

/// Classifies the global fixings committed since the last restart.
fn fixing_restart_decision(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    initial_dual: Option<&number::Rational>,
) -> RestartDecision {
    let prob = &ctx.problems.problem;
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
    } else if valid_fixings > 0
        && (high_fixings
            || eq_row_ratio_pm(prob) >= mip_policy.search.epoch.restart_eq_ratio_per_mille.get())
    {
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

/// Search-loop accounting the restarted root stage charges and reports into.
pub(crate) struct RootRestartHooks<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_ledger: &'a mut heur::HeuristicLedger,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Outcome of [`apply_root_restart`].
pub(crate) enum RootRestartOutcome {
    /// No committed fixing mapped to the original space; nothing changed.
    Skipped,
    /// The fixed formulation is infeasible and no incumbent exists.
    Infeasible,
    /// The fixed formulation is infeasible, so the incumbent is optimal and the frontier closed.
    Closed,
    /// The tree continues on the restarted formulation from its re-solved root.
    Restarted(Box<RestartedRoot>),
    /// The slice budget stopped the restarted root stage; the next slice resumes it.
    Suspended(SuspendedRestartRoot),
}

/// A restarted root stage stopped by a slice budget, with the root LP work it measured.
pub(crate) struct SuspendedRestartRoot {
    stage: Box<root::SuspendedRootStage>,
    root_lp_sub_ticks: u64,
}

/// Root state of the restarted formulation that the tree loop adopts.
pub(crate) struct RestartedRoot {
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

/// Re-presolves the original problem under the committed global fixings and re-runs the root
/// stage on it, so the tree resumes from a cut root relaxation rather than a bare node.
///
/// Cuts and clauses are dropped: they were derived on the previous reduced formulation, whose
/// dual reductions the new presolve need not repeat. Pseudocosts only steer, so they carry over
/// on every column both formulations keep unmerged.
pub(crate) fn apply_root_restart(
    coord: &mut commit::CoordinatorState,
    ctx_arc: &mut Arc<state::LevelContext>,
    barrier_runner: &mut barrier::BarrierRunner,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    hooks: RootRestartHooks<'_>,
    cut_schedule: root::RootCutSchedule,
) -> Result<RootRestartOutcome, search::SearchError> {
    let new_ctx = match execute_restart(
        coord,
        ctx_arc,
        mip_policy,
        cancel,
        hooks.global_clock,
        hooks.global_metrics,
    )? {
        ExecuteRestartOutcome::Infeasible => return Ok(close_under_cutoff(coord, mip_policy)),
        ExecuteRestartOutcome::Skipped => return Ok(RootRestartOutcome::Skipped),
        ExecuteRestartOutcome::Restarted { ctx, orig_fixings } => {
            coord.orig_fixings = orig_fixings;
            ctx
        }
    };
    let col_map = |old_col| restarted_column(ctx_arc, &new_ctx, old_col);
    coord.pseudocost_table = Arc::new(coord.pseudocost_table.remapped(col_map));
    coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
    coord.pseudocosts =
        coordinator::remap_pending_pseudocosts(std::mem::take(&mut coord.pseudocosts), col_map)
            .unwrap_or_default();
    *ctx_arc = new_ctx;

    coord.global_fixings = reduced_costs::GlobalFixingTable::new();
    coord.pool_rev = coord.pool_rev.saturating_add(1);
    coord.conflict_store = Arc::new(crate::kernel::conflict::ConflictStore::from_policy(
        &mip_policy.kernel,
    ));
    coord.clauses_rev = coord.clauses_rev.saturating_add(1);
    coord.paused_tasks.clear();
    coord.last_primals = None;
    coord.last_frac_snapshot = None;
    coord.last_frac_snapshot_rev = 0;
    coord.last_rens_frac_snapshot_rev = 0;
    coord.fixings_at_restart = 0;
    coord.cut_pool = Arc::new(pool::CutPool::with_capacity(
        usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
    ));

    run_restarted_root(
        coord,
        ctx_arc,
        barrier_runner,
        mip_policy,
        cancel,
        hooks,
        (None, cut_schedule),
    )
}

/// Runs, or resumes from `resume.0`, the root stage of a restarted formulation and adopts its
/// outcome: the frontier, worker slots, cut pool, incumbent and dual bound.
pub(crate) fn run_restarted_root(
    coord: &mut commit::CoordinatorState,
    ctx_arc: &Arc<state::LevelContext>,
    barrier_runner: &mut barrier::BarrierRunner,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    hooks: RootRestartHooks<'_>,
    resume: (Option<SuspendedRestartRoot>, root::RootCutSchedule),
) -> Result<RootRestartOutcome, search::SearchError> {
    let (suspended, cut_schedule) = resume;
    let (stage, prior_root_lp_sub_ticks) =
        suspended.map_or((None, 0), |s| (Some(s.stage), s.root_lp_sub_ticks));
    let epoch_gen = u32::try_from(coord.generation).unwrap_or(u32::MAX);
    let mut cut_pool = std::mem::replace(
        &mut coord.cut_pool,
        Arc::new(pool::CutPool::with_capacity(0)),
    );
    let mut root_metrics = metrics::Metrics::new();
    let clock_before = hooks.global_clock.cumulative_sub_ticks();
    let execution = barrier_runner.execution().clone();
    let held_limits = coord.held_limits.clone();
    let root_out = root::run_root_stage(
        root::RootStageRequest {
            ctx: ctx_arc,
            mip_policy,
            execution: &execution,
            carried_incumbent: coord.incumbent.clone(),
            exact_held: &held_limits,
            warm_basis: None,
            cancel,
            resume: stage,
            prior_root_lp_sub_ticks,
            prior_lp_cost: hooks.global_metrics.lp_cost(),
            cut_schedule,
            pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
        },
        root::RootStageTargets {
            cut_pool: Arc::make_mut(&mut cut_pool),
            fixings: &mut coord.global_fixings,
            global_clock: hooks.global_clock,
            global_metrics: &mut root_metrics,
            heur_ledger: hooks.heur_ledger,
            observer: hooks.observer,
        },
    )?;
    let root_lp_sub_ticks = prior_root_lp_sub_ticks
        .saturating_add(root_metrics.phase_sub_ticks(metrics::Phase::RootLp));
    // Root-stage setup no phase window covers (lowering, propagation setup) is restart overhead.
    let unattributed = hooks
        .global_clock
        .cumulative_sub_ticks()
        .saturating_sub(clock_before)
        .saturating_sub(root_metrics.total_phase_sub_ticks());
    root_metrics.record_phase(metrics::Phase::RestartLexHandoff, unattributed);
    coordinator::merge_into_metrics(hooks.global_metrics, &root_metrics);
    coord.cut_pool = cut_pool;

    let (incumbents, root_dual, next) = match root_out {
        root::RootStageOutcome::Infeasible => {
            // The formulation changed, so the tree still adopts the (empty) restarted root.
            return Ok(match close_under_cutoff(coord, mip_policy) {
                RootRestartOutcome::Closed => {
                    RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                        root_basis: None,
                        root_reduced_costs: None,
                    }))
                }
                other => other,
            });
        }
        root::RootStageOutcome::Optimal {
            incumbent,
            dual_bound,
            root_reduced_costs,
        } => {
            coord.frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            (
                vec![incumbent],
                Some(dual_bound),
                RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: None,
                    root_reduced_costs,
                })),
            )
        }
        root::RootStageOutcome::Unbounded { .. } => {
            reset_bare_root(coord, None, mip_policy);
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            (
                Vec::new(),
                None,
                RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: None,
                    root_reduced_costs: None,
                })),
            )
        }
        root::RootStageOutcome::Stopped {
            best_dual_bound,
            incumbent,
            root_reduced_costs,
            suspended,
            ..
        } => {
            reset_bare_root(coord, best_dual_bound.clone(), mip_policy);
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            let next = match suspended {
                Some(stage) if cut_schedule == root::RootCutSchedule::RunInStage3Resumable => {
                    RootRestartOutcome::Suspended(SuspendedRestartRoot {
                        stage,
                        root_lp_sub_ticks,
                    })
                }
                _ => RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: None,
                    root_reduced_costs,
                })),
            };
            (incumbent.into_iter().collect(), best_dual_bound, next)
        }
        root::RootStageOutcome::ReadyForTree(ready) => {
            let ready = *ready;
            let mut frontier = ready.frontier;
            let mut restarted_frontier =
                store::FrontierQueue::new(mip_policy.branch.node_selection);
            while let Some(node) = frontier.pop_next() {
                let mut fresh =
                    store::StoredNode::root(coord.node_allocator.next_id(), coord.generation);
                fresh.bound = node.bound;
                fresh.payload = node.payload;
                restarted_frontier.push(fresh);
            }
            coord.frontier = restarted_frontier;
            barrier_runner.reseed_from_root(
                ctx_arc,
                barrier::RootSeed {
                    lowered: ready.lowered,
                    root_basis: ready.root_basis.clone(),
                    worker0_lp: ready.initial_worker0_lp,
                    completion: ready.completion,
                    zero_root_flags: ready.zero_root_flags,
                },
                mip_policy,
                epoch_gen,
            )?;
            coord.last_primals = ready.root_primals.map(Arc::new);
            let mut incumbents = ready.verified_incumbents;
            incumbents.extend(ready.incumbent);
            (
                incumbents,
                ready.best_dual_bound,
                RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: ready.root_basis,
                    root_reduced_costs: ready.root_reduced_costs,
                })),
            )
        }
    };

    if let Some(d) = root_dual
        && coord.best_dual_bound.as_ref().is_none_or(|cur| d > *cur)
    {
        coord.best_dual_bound = Some(d);
    }
    let mut merged = coord.incumbent.take();
    for inc in incumbents {
        merged = commit::merge_inc(merged, Some(inc));
    }
    coord.incumbent = merged;
    coord
        .frontier
        .set_incumbent_present(if coord.incumbent.is_some() {
            policy::Switch::On
        } else {
            policy::Switch::Off
        });
    coord.incumbent_kernel_pool.clear();
    if let Some(crushed) = coord
        .incumbent
        .as_ref()
        .and_then(|inc| commit::crush_incumbent_for_pool(ctx_arc, inc))
    {
        let _ = commit::push_incumbent_kernel_pool(&mut coord.incumbent_kernel_pool, crushed);
    }
    coord.incumbent_rev = coord.incumbent_rev.saturating_add(1);

    Ok(next)
}

/// Settles a fixed formulation proven infeasible: the fixings only exclude solutions no better
/// than the incumbent, so an incumbent is optimal; without one the level is infeasible.
fn close_under_cutoff(
    coord: &mut commit::CoordinatorState,
    mip_policy: &policy::MipPolicy,
) -> RootRestartOutcome {
    let Some(inc) = coord.incumbent.as_ref() else {
        return RootRestartOutcome::Infeasible;
    };
    coord.best_dual_bound = Some(inc.point.objective.clone());
    coord.frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    coord.paused_tasks.clear();
    RootRestartOutcome::Closed
}

/// Replaces the frontier with one bare root node carrying `bound` (or the global bound).
fn reset_bare_root(
    coord: &mut commit::CoordinatorState,
    bound: Option<number::Rational>,
    mip_policy: &policy::MipPolicy,
) {
    let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    let mut r_node = store::StoredNode::root(coord.node_allocator.next_id(), coord.generation);
    r_node.bound.lower = match (bound, coord.best_dual_bound.clone()) {
        (Some(b), Some(cur)) => Some(if b > cur { b } else { cur }),
        (b, cur) => b.or(cur),
    };
    frontier.push(r_node);
    coord.frontier = frontier;
}

/// Maps a column of the pre-restart reduced space onto the restarted one when both keep it as
/// the same unmerged original column.
fn restarted_column(
    old: &state::LevelContext,
    new: &state::LevelContext,
    old_col: problem::column::Id,
) -> Option<problem::column::Id> {
    let orig = old.problems.postsolve.unmerged_original_column(old_col)?;
    let new_ps = &new.problems.postsolve;
    let new_col = match new_ps.column_fates() {
        None => orig,
        Some(fates) => match fates.get(orig.slot())? {
            postsolve::Fate::Kept(col) => *col,
            _ => return None,
        },
    };
    (new_ps.unmerged_original_column(new_col) == Some(orig)).then_some(new_col)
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
    /// Safe dual bound of the root relaxation the tree searched, `None` if none was proven.
    pub(crate) root_dual_bound: Option<number::Rational>,
    /// Candidate linear recession ray detected at the root prior to tree search.
    pub(crate) candidate_ray: Option<proof::Ray>,
    #[cfg(not(feature = "vipr"))]
    pub(crate) is_vipr: bool,
    pub(crate) table_retention: TableRetention,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Confirms an optimum the exhausted tree claims. Whenever any leaf closed without a confirmed
/// dual bound (or no safe root/global dual bound was established), the tree's leaves may have
/// closed on 2^53 steering stand-ins: only a recession ray verified at the incumbent proves
/// `Unbounded`, and any `Bounded` or `Undecided` recession result stops the solve cleanly with
/// no dual bound (never claiming `Optimal`).
fn settle_exhausted_tree(
    input: &TreeFinalizeInput<'_>,
    status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
    coord: &mut commit::CoordinatorState,
    global_clock: &mut clock::GlobalClock,
) -> (search::SolveStatus, Option<proof::Ray>) {
    if status != search::SolveStatus::Optimal
        || (!coord.has_unproved_leaf_closure()
            && (input.root_dual_bound.is_some() || coord.best_dual_bound.is_some()))
    {
        return (status, None);
    }
    let orig_prob = &input.ctx.problems.original_problem;
    let base_pt = incumbent.and_then(|inc| search::recession::incumbent_to_point(orig_prob, inc));
    let held_ids = &coord.held_level_ids;
    let held_levels = proof::HeldLevels::Only(held_ids);
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        input.mip_policy.execution.family_weights(),
    );
    let recession = search::recession::settle_at_with_held_levels(
        orig_prob,
        input.active_level,
        base_pt.as_ref(),
        held_levels,
        input.mip_policy,
        input.cancel,
        &mut clk,
    );
    global_clock.merge_deltas([clk.take_delta()]);
    match recession {
        search::recession::Recession::Ray(ray) => {
            let valid_at_orig = base_pt.is_some()
                || !search::recession::has_unfixed_indicators_or_families(orig_prob);
            if incumbent.is_some() && valid_at_orig {
                coord.best_dual_bound = None;
                (search::SolveStatus::Unbounded, Some(ray))
            } else {
                (
                    commit::strict_anytime_stop_status(incumbent, clock::StopReason::Fault),
                    None,
                )
            }
        }
        search::recession::Recession::Bounded => (
            commit::strict_anytime_stop_status(incumbent, clock::StopReason::WorkLimit),
            None,
        ),
        search::recession::Recession::Undecided { reason } => {
            (commit::strict_anytime_stop_status(incumbent, reason), None)
        }
    }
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
    let (mut final_status, mut ray) = settle_exhausted_tree(
        &input,
        final_status,
        polished_inc.as_ref(),
        &mut coord,
        &mut global_clock,
    );
    if matches!(
        final_status,
        search::SolveStatus::UnsettledStopped {
            reason
        } if reason != clock::StopReason::Cancelled
    ) && let Some(ref cand_ray) = input.candidate_ray
    {
        let mut ray_clk = clock::DetClock::new(
            clock::WorkerId::MAIN,
            input.mip_policy.execution.family_weights(),
        );
        if let Ok(orig_ray) = search::pure_lp::original_ray_at_with_held_levels(
            Some(cand_ray.clone()),
            &input.ctx.problems.original_problem,
            input.active_level,
            proof::HeldLevels::Only(&coord.held_level_ids),
            None,
            (input.mip_policy, input.cancel),
            &mut ray_clk,
        ) {
            final_status = search::SolveStatus::InfeasibleOrUnbounded;
            ray = Some(orig_ray);
        }
        global_clock.merge_deltas([ray_clk.take_delta()]);
    } else if matches!(
        final_status,
        search::SolveStatus::FeasibleStopped {
            reason
        } if reason != clock::StopReason::Cancelled
    ) && let Some(ref inc) = polished_inc
        && let Some(ref cand_ray) = input.candidate_ray
    {
        let pt = search::recession::incumbent_to_point(&input.ctx.problems.original_problem, inc);
        let valid_without_pt = pt.is_some()
            || !search::recession::has_unfixed_indicators_or_families(
                &input.ctx.problems.original_problem,
            );
        if valid_without_pt {
            let mut ray_clk = clock::DetClock::new(
                clock::WorkerId::MAIN,
                input.mip_policy.execution.family_weights(),
            );
            if let Ok(orig_ray) = search::pure_lp::original_ray_at_with_held_levels(
                Some(cand_ray.clone()),
                &input.ctx.problems.original_problem,
                input.active_level,
                proof::HeldLevels::Only(&coord.held_level_ids),
                pt.as_ref(),
                (input.mip_policy, input.cancel),
                &mut ray_clk,
            ) {
                coord.best_dual_bound = None;
                final_status = search::SolveStatus::Unbounded;
                ray = Some(orig_ray);
            }
            global_clock.merge_deltas([ray_clk.take_delta()]);
        }
    }

    if matches!(
        final_status,
        search::SolveStatus::Optimal | search::SolveStatus::Infeasible
    ) {
        global_metrics
            .record_tree_progress(coord.close_tree_by_proof(global_clock.cumulative_sub_ticks()));
    }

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
        ray,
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

    use milp_core::{clock, domain, exec, problem, space};
    use milp_exact::number;

    use crate::branch::{self, reduced_costs, state, store};
    use crate::cuts::{cut, pool};
    use crate::heur;
    use crate::kernel::{metrics, structure};
    use crate::lp_bridge::direct;
    use crate::policy;
    use crate::search::{self, barrier, commit, root};

    struct RestartFixture {
        ctx: Arc<state::LevelContext>,
        coord: commit::CoordinatorState,
        runner: barrier::BarrierRunner,
        cols: Vec<problem::column::Id>,
    }

    /// Covering model `sum x >= n / 4` with costs `1..=n`, an all-ones incumbent and an observed
    /// pseudocost on every column; `fix` lists the committed global fixings.
    fn restart_fixture(
        n: usize,
        fix: impl Fn(&[problem::column::Id]) -> Vec<reduced_costs::GlobalFixing>,
    ) -> RestartFixture {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let need = i64::try_from(n / 4).expect("need").max(1);
        b.add_linear_domain(
            cols.iter().map(|&c| (c, 1)).collect(),
            domain::Range::AtLeast(need),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().zip(1_i64..).map(|(&c, w)| (c, w)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let _ = fixings.merge_fixings(&fix(&cols));
        let total: i64 = (1_i64..).take(n).sum();
        let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
        frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier,
            cut_pool: pool::CutPool::with_capacity(8),
            fixings,
            incumbent: Some(search::IncumbentRecord::for_test(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64); n],
                    objective: number::Rational::from(total),
                    source: heur::CandidateSource::Rounding,
                    slot: policy::HeuristicSlot::GLOBAL,
                },
                vec![number::Rational::from(total)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::zero()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        let table = Arc::make_mut(&mut coord.pseudocost_table);
        for &c in &cols {
            table.record_observation(c, branch::BranchDirection::Up, 1_000, 1, mip.branch.scoring);
        }
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lowered"));
        let runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("workers")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");

        RestartFixture {
            ctx,
            coord,
            runner,
            cols,
        }
    }

    fn run_restart(fx: &mut RestartFixture) -> super::RootRestartOutcome {
        let mip = policy::MipPolicy::default();
        let mut clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut metrics = metrics::Metrics::new();
        let mut ledger = heur::HeuristicLedger::new();
        let mut observer = search::NullObserver;
        super::apply_root_restart(
            &mut fx.coord,
            &mut fx.ctx,
            &mut fx.runner,
            &mip,
            None,
            super::RootRestartHooks {
                global_clock: &mut clock,
                global_metrics: &mut metrics,
                heur_ledger: &mut ledger,
                observer: &mut observer,
            },
            root::RootCutSchedule::RunInStage3,
        )
        .expect("restart")
    }

    #[test]
    fn root_restart_resolves_the_fixed_root_and_carries_kept_pseudocosts_across_ladder() {
        for n in [8_usize, 24, 64] {
            // Fixing the costliest half to zero leaves the cheap half for the restarted root.
            let mut fx = restart_fixture(n, |cols| {
                cols.iter()
                    .skip(n / 2)
                    .map(|&c| {
                        reduced_costs::GlobalFixing::new(
                            c,
                            domain::Side::Upper,
                            0,
                            structure::global_validity(),
                        )
                    })
                    .collect()
            });
            let old_ctx = Arc::clone(&fx.ctx);
            let old_inc = fx
                .coord
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());

            let outcome = run_restart(&mut fx);
            assert!(matches!(outcome, super::RootRestartOutcome::Restarted(_)));
            assert!(!Arc::ptr_eq(&old_ctx, &fx.ctx));
            assert_eq!(fx.coord.generation, 1);
            let inc = fx
                .coord
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());
            assert!(inc.is_some() && inc <= old_inc);
            // The re-solved root either closes the level or opens the restarted generation.
            if fx.coord.frontier.is_empty() {
                assert!(fx.coord.best_dual_bound.is_some() && fx.coord.best_dual_bound >= inc);
            }
            while let Some(node) = fx.coord.frontier.pop_next() {
                assert_eq!(node.tree.generation, 1);
            }
            for (i, &c) in fx.cols.iter().enumerate() {
                let mapped = super::restarted_column(&old_ctx, &fx.ctx, c);
                // A fixed column either leaves the formulation or keeps its fixed bound.
                if i >= n / 2
                    && let Some(m) = mapped
                {
                    let col = fx.ctx.problems.problem.columns().get(m).expect("col");
                    assert_eq!(col.upper(), problem::column::Side::Finite(0));
                }
                let carried = mapped.and_then(|m| fx.coord.pseudocost_table.entry(m));
                assert_eq!(carried.is_some(), mapped.is_some());
            }
            assert_eq!(fx.coord.pseudocost_table.global_up_mean_ppm(), Some(1_000));
        }
    }

    #[test]
    fn root_restart_on_contradictory_fixings_settles_the_incumbent_across_ladder() {
        for n in [8_usize, 24, 64] {
            let mut fx = restart_fixture(n, |cols| {
                let v = structure::global_validity();
                cols.first().map_or_else(Vec::new, |&c| {
                    vec![
                        reduced_costs::GlobalFixing::new(c, domain::Side::Lower, 1, v),
                        reduced_costs::GlobalFixing::new(c, domain::Side::Upper, 0, v),
                    ]
                })
            });
            let inc = fx
                .coord
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone());

            let outcome = run_restart(&mut fx);
            assert!(matches!(outcome, super::RootRestartOutcome::Closed));
            assert!(fx.coord.frontier.is_empty());
            assert_eq!(fx.coord.best_dual_bound, inc);

            fx.coord.incumbent = None;
            assert!(matches!(
                run_restart(&mut fx),
                super::RootRestartOutcome::Infeasible
            ));
        }
    }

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

    #[test]
    fn tree_entry_restart_follows_the_fixing_fraction_without_a_work_delay_across_ladder() {
        for n in [16_usize, 48, 128] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            b.add_linear_domain(
                vars.iter().map(|&v| (v, 1)).collect(),
                domain::Range::AtLeast(1),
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
            let coord_with = |fixed: usize| {
                let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
                frontier.push(store::StoredNode::root(space::node::NodeId::new(0, 1), 0));
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let fix: Vec<_> = vars
                    .iter()
                    .take(fixed)
                    .map(|&v| {
                        reduced_costs::GlobalFixing::new(
                            v,
                            domain::Side::Upper,
                            0,
                            ctx.problems.problem.validity(),
                        )
                    })
                    .collect();
                let _ = fixings.merge_fixings(&fix);
                commit::CoordinatorState::new(commit::CoordinatorInit {
                    mip_policy: mip,
                    frontier,
                    cut_pool: pool::CutPool::with_capacity(8),
                    fixings,
                    incumbent: None,
                    incumbent_kernel_pool: Vec::new(),
                    best_dual_bound: Some(number::Rational::zero()),
                    held_limits: Vec::new(),
                    root_primals: None,
                })
            };
            let progress = usize::try_from(mip.search.epoch.restart_progress_per_mille.get())
                .expect("per mille");
            let below = coord_with(n * progress / 1_000 - 1);
            let at = coord_with((n * progress).div_ceil(1_000));
            assert!(
                !super::should_restart_at_tree_entry(&below, &ctx, &mip, 0),
                "n={n}"
            );
            assert!(
                super::should_restart_at_tree_entry(&at, &ctx, &mip, 0),
                "n={n}"
            );
            let max = mip.search.epoch.restarts_max.get();
            assert!(!super::should_restart_at_tree_entry(&at, &ctx, &mip, max));
            let mut vipr = mip;
            vipr.cert.mode = policy::CertifiedMode::Vipr;
            assert!(!super::should_restart_at_tree_entry(&at, &ctx, &vipr, 0));
        }
    }
}
