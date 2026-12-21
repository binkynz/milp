//! Bounded re-presolve execution, original-problem fixing application, and restart bookkeeping.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::metrics;
use milp_model::{ablation, policy};
use milp_presolve::{self as presolve, record as presolve_record};

use super::root_restart::build_level_ctx;
use crate as search;
use crate::branch::{reduced_costs, state};
use crate::commit;

/// Runs presolve bounded by remaining global/level work limits and merges work into `global_clock`.
pub(crate) fn run_bounded_presolve(
    problem: &problem::Problem,
    presolve_pol: policy::PresolvePolicy,
    acceptance: space::Acceptance,
    mip_policy: &policy::MipPolicy,
    ablation: &ablation::AblationOverrides,
    clocks: (&mut clock::GlobalClock, &mut clock::DetClock),
    cancel: Option<&clock::CancelToken>,
) -> Result<(presolve_record::Outcome, u64), search::SearchError> {
    let (global_clock, pre_clk) = clocks;
    let t_pre = pre_clk.spent_sub_ticks();
    let out = if let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock) {
        let mut frame = pre_clk.push_frame_sub_ticks(rem);
        let res = presolve::Presolve::run_with_ablation(
            problem,
            presolve_pol,
            acceptance,
            None,
            cancel,
            ablation,
            frame.clock_mut(),
        )?;
        let _ = frame.finish();
        res
    } else {
        presolve::Presolve::run_with_ablation(
            problem,
            presolve_pol,
            acceptance,
            None,
            cancel,
            ablation,
            pre_clk,
        )?
    };
    let spent = pre_clk.spent_sub_ticks().saturating_sub(t_pre);
    let delta = pre_clk.take_delta();
    global_clock.merge_deltas([delta]);

    Ok((out, spent))
}

pub(super) enum ExecuteRestartOutcome {
    Restarted {
        ctx: Arc<state::LevelContext>,
        orig_fixings: Vec<reduced_costs::GlobalFixing>,
    },
    Infeasible,
    Skipped,
}

/// Applies committed global fixings onto original problem bounds and re-runs presolve with
/// optional effort escalation while conserving incumbents and valid cuts/clauses.
pub(super) fn execute_restart(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    ablation: &ablation::AblationOverrides,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<ExecuteRestartOutcome, search::SearchError> {
    let cur_fixings = coord
        .fixings
        .table
        .active_slice(ctx.objective.active_level, None);
    let mut all_orig_fixings = coord.fixings.orig_fixings.clone();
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
    if mip_policy.search.epoch.restart.presolve_escalation.is_on() {
        let doubled = presolve_pol.budget.rounds.get().saturating_mul(2).max(1);
        presolve_pol.budget.rounds = policy::PositiveCount::const_new(doubled);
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
        ablation,
        (global_clock, &mut clk),
        cancel,
    )?;
    global_metrics.record_phase(metrics::Phase::Presolve, spent_pre);

    match presolve_out {
        presolve_record::Outcome::Infeasible { .. } => Ok(ExecuteRestartOutcome::Infeasible),
        presolve_record::Outcome::Reduced(reduced) => {
            let next_ctx = build_level_ctx(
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
            let next_ctx = build_level_ctx(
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
            let next_ctx = build_level_ctx(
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

pub(super) fn record_restart_bookkeeping(
    coord: &mut commit::CoordinatorState,
    global_metrics: &mut metrics::Metrics,
) {
    coord.restart.generation = coord.restart.generation.saturating_add(1);
    coord.restart.nodes_processed_at_restart = global_metrics.nodes_processed();
    coord.restart.node_lp_at_restart = global_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let restart_delta = metrics::MetricsDelta {
        restarts: 1,
        ..metrics::MetricsDelta::new()
    };
    global_metrics.merge_delta(&restart_delta);
    coord.tree.node_allocator.reset_epoch(
        u32::try_from(coord.restart.generation).unwrap_or(u32::MAX),
        1,
    );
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

pub(super) fn eq_row_ratio_pm(problem: &problem::Problem) -> u32 {
    let total = problem.constraints().len().max(1);
    let eq = problem
        .constraints()
        .linear()
        .filter(|(_, lin)| lin.bounds().0.is_some() && lin.bounds().0 == lin.bounds().1)
        .count();

    u32::try_from(eq.saturating_mul(1_000) / total).unwrap_or(1_000)
}

pub(super) fn integer_sqrt(n: u64) -> u64 {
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
