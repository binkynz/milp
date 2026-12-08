//! Deterministic fixed-coordinate restart evaluation and formulation re-presolve.
//!
//! Decides restarts exclusively from deterministic [`metrics::SearchMetrics`] counters and
//! committed global fixings at epoch barriers (never inspecting wall clocks or remaining budgets),
//! lifts valid global fixings back to original coordinates, and re-presolves via `milp-presolve`
//! while preserving valid incumbents and conserving global dual lower bounds.

use std::sync::Arc;

use milp_core::model::{column, problem};
use milp_core::space::{acceptor, validity};
use milp_core::{clock, domain};
use milp_cuts::pool;
use milp_lp::structure;
use milp_presolve::{outcome as presolve_outcome, postsolve, primal, scheduler as presolve_sched};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{conflict, pseudocost, reduced_costs, state};

/// Deterministic barrier decision on whether to trigger a formulation restart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RestartDecision {
    /// Continue the current formulation without restarting.
    None,
    /// Trigger a restart with the specified [`types::RestartScope`].
    Apply(types::RestartScope),
}

/// Outcome of executing a restart transition at an epoch barrier.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum RestartOutcome {
    /// Restart completed with an updated [`state::LevelContext`] for the next generation.
    Restarted {
        /// New level context (freshly presolved on `RestartRoot`, or refreshed on `CleanFrontier`).
        new_ctx: Arc<state::LevelContext>,
        /// Deterministic presolve work units consumed during re-presolve.
        presolve_raw: u64,
        /// Monotonic worker clock delta recording the re-presolve work for [`clock::GlobalClock`].
        clock_delta: clock::ClockDelta,
    },
    /// Tightened global fixings proved the level infeasible during re-presolve.
    ProvenInfeasible {
        /// Deterministic presolve work units consumed before contradiction.
        presolve_raw: u64,
        /// Monotonic worker clock delta recording the re-presolve work for [`clock::GlobalClock`].
        clock_delta: clock::ClockDelta,
    },
}

/// Evaluates deterministically at an epoch barrier whether a restart should fire.
#[must_use]
pub fn evaluate_restart(
    cfg: &config::EngineConfig,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    ctx: &state::LevelContext,
    restarts_done: u16,
    last_restart_nodes: u64,
) -> RestartDecision {
    if cfg.runtime.certified.is_on() || shared.tree.node_store.is_empty() {
        return RestartDecision::None;
    }
    let types::RestartRule::Bounded {
        max_restarts,
        cooldown_nodes,
        min_fixings,
    } = cfg.control.restart.rule
    else {
        return RestartDecision::None;
    };

    if restarts_done >= max_restarts {
        return RestartDecision::None;
    }
    if metrics_state
        .nodes_processed()
        .saturating_sub(last_restart_nodes)
        < cooldown_nodes
    {
        return RestartDecision::None;
    }

    let valid_fixings = shared
        .tree
        .global_fixings
        .iter()
        .filter(|f| {
            f.validity.region() == validity::Region::Global
                && f.validity.reach().holds_at(ctx.objective.active_level)
        })
        .count();
    if valid_fixings < usize::try_from(min_fixings).unwrap_or(usize::MAX) {
        return RestartDecision::None;
    }

    RestartDecision::Apply(cfg.control.restart.scope)
}

/// Applies the requested [`types::RestartScope`] at an epoch barrier, lifting valid global fixings
/// to original coordinates and re-presolving on `RestartRoot` while conserving global dual bounds.
pub fn execute_restart(
    scope: types::RestartScope,
    cfg: &config::EngineConfig,
    ctx: &state::LevelContext,
    shared: &mut state::SharedState,
    remaining_work: Option<u64>,
    cancel: Option<&clock::CancelToken>,
) -> RestartOutcome {
    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    let inc_bound = shared.incumbent_objective().cloned();

    match scope {
        types::RestartScope::CleanFrontier => {
            shared
                .tree
                .node_store
                .apply_restart(scope, &cfg.control.memory, inc_bound.as_ref());
            shared.tree.pseudocosts.clear_restart_updates();
            let clock_delta = work_clock.take_delta();
            RestartOutcome::Restarted {
                new_ctx: Arc::new(ctx.clone()),
                presolve_raw: 0,
                clock_delta,
            }
        }
        types::RestartScope::RestartRoot => {
            let Some(tightened_orig) = apply_lifted_fixings(ctx, &shared.tree.global_fixings)
            else {
                let clock_delta = work_clock.take_delta();
                return RestartOutcome::ProvenInfeasible {
                    presolve_raw: 0,
                    clock_delta,
                };
            };
            let tightened_orig_arc = Arc::new(tightened_orig);

            let (new_prob, new_postsolve, new_structure) =
                if cfg.relaxation.presolve.enabled.is_on() && !cfg.runtime.certified.is_on() {
                    if let Ok(pset) = cfg.relaxation.presolve.to_presolve_settings() {
                        let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
                        let mut limit_frame =
                            work_clock.push_frame(remaining_work.unwrap_or(u64::MAX / 2));
                        let mut sched = presolve_sched::PresolveScheduler::new(
                            limit_frame.clock_mut(),
                            cancel_atom,
                        );
                        let no_hold = primal::NoHold::new();
                        let acceptance = if tightened_orig_arc.families().is_empty() {
                            acceptor::Acceptance::Every
                        } else {
                            acceptor::Acceptance::Refusing
                        };
                        let mut kept_columns: Vec<column::Id> = Vec::new();
                        if cfg.search.symmetry.enabled.is_on()
                            && let Some(sym) = ctx.symmetry.as_deref()
                            && !sym.is_empty()
                        {
                            kept_columns = sym
                                .support_columns()
                                .iter()
                                .filter_map(|&col| ctx.problems.postsolve.original(col))
                                .collect();
                            kept_columns.sort_unstable();
                            kept_columns.dedup();
                        }
                        let presolve_out = primal::Presolve::run_scheduled_with_kept(
                            &tightened_orig_arc,
                            pset,
                            &no_hold,
                            acceptance,
                            &mut sched,
                            &kept_columns,
                        );
                        let _ = limit_frame.finish();
                        match presolve_out {
                            presolve_outcome::Outcome::Infeasible(_) => {
                                let clock_delta = work_clock.take_delta();
                                let spent = clock_delta.raw_units();
                                return RestartOutcome::ProvenInfeasible {
                                    presolve_raw: spent,
                                    clock_delta,
                                };
                            }
                            presolve_outcome::Outcome::Reduced(reduced) => (
                                Arc::clone(reduced.problem()),
                                Arc::clone(reduced.postsolve()),
                                reduced.structure().clone(),
                            ),
                            presolve_outcome::Outcome::Unchanged(_)
                            | presolve_outcome::Outcome::Stopped { .. }
                            | _ => (
                                Arc::clone(&tightened_orig_arc),
                                Arc::new(postsolve::Postsolve::identity()),
                                structure::Structure::new(),
                            ),
                        }
                    } else {
                        (
                            Arc::clone(&tightened_orig_arc),
                            Arc::new(postsolve::Postsolve::identity()),
                            structure::Structure::new(),
                        )
                    }
                } else {
                    (
                        Arc::clone(&tightened_orig_arc),
                        Arc::new(postsolve::Postsolve::identity()),
                        structure::Structure::new(),
                    )
                };

            let mut new_ctx = state::LevelContext::new(
                new_prob,
                tightened_orig_arc,
                new_postsolve,
                &new_structure,
                ctx.objective.active_level,
                ctx.objective.held_limits.clone(),
            )
            .with_exact_held_limits(ctx.objective.exact_held_limits.clone());
            if let (Some(rm), Some(rs)) = (&ctx.raw.raw_model, &ctx.raw.rescale) {
                new_ctx = new_ctx.with_raw(Arc::clone(rm), Arc::clone(rs));
            }

            shared
                .tree
                .node_store
                .apply_restart(scope, &cfg.control.memory, inc_bound.as_ref());
            shared.tree.global_fixings.clear();
            shared.cuts.cut_pool =
                pool::CutPool::new().with_proof_retention(if cfg.runtime.certified.is_on() {
                    pool::ProofRetention::ArchiveOnEvict
                } else {
                    pool::ProofRetention::LiveOnly
                });
            shared.cuts.cut_scheduler.wake_all();
            shared.cuts.conflict_clauses = conflict::ConflictClauseStore::new(
                usize::try_from(cfg.search.conflict.limits.max_clauses.get())
                    .unwrap_or(conflict::DEFAULT_MAX_CLAUSES),
                usize::try_from(cfg.search.conflict.limits.max_width.get())
                    .unwrap_or(conflict::DEFAULT_MAX_WIDTH),
            );
            shared.tree.pseudocosts =
                pseudocost::PseudocostTable::new(new_ctx.problems.problem.columns().len());

            let clock_delta = work_clock.take_delta();
            let presolve_raw = clock_delta.raw_units();

            RestartOutcome::Restarted {
                new_ctx: Arc::new(new_ctx),
                presolve_raw,
                clock_delta,
            }
        }
    }
}

fn apply_lifted_fixings(
    ctx: &state::LevelContext,
    fixings: &[reduced_costs::GlobalFixing],
) -> Option<problem::MipProblem> {
    let orig = &ctx.problems.original_problem;
    let mut cols: Vec<column::Column> = orig.columns().iter().map(|(_, c)| *c).collect();

    for fixing in fixings {
        if fixing.validity.region() != validity::Region::Global
            || !fixing.validity.reach().holds_at(ctx.objective.active_level)
        {
            continue;
        }
        let Some(orig_col) = ctx.problems.postsolve.original(fixing.column) else {
            continue;
        };
        if !matches!(
            ctx.problems.postsolve.status(orig_col),
            Some(postsolve::Fate::Kept(mapped)) if mapped == fixing.column
        ) {
            continue;
        }
        let Some(col_def) = cols.get_mut(orig_col.slot()) else {
            continue;
        };
        let (mut lo, mut hi) = (col_def.lower(), col_def.upper());
        match fixing.side {
            domain::Side::Lower => {
                let tighten = match lo {
                    column::Side::Free => true,
                    column::Side::Finite(cur) => fixing.value > cur,
                };
                if tighten {
                    lo = column::Side::Finite(fixing.value);
                }
            }
            domain::Side::Upper => {
                let tighten = match hi {
                    column::Side::Free => true,
                    column::Side::Finite(cur) => fixing.value < cur,
                };
                if tighten {
                    hi = column::Side::Finite(fixing.value);
                }
            }
        }
        if let (column::Side::Finite(l), column::Side::Finite(u)) = (lo, hi)
            && l > u
        {
            return None;
        }
        if let Ok(updated) = column::Column::sided(lo, hi, col_def.integrality()) {
            *col_def = updated;
        }
    }

    let mut tightened = problem::MipProblem::new(
        column::Columns::new(cols),
        orig.rows().clone(),
        orig.indicators().clone(),
        orig.objectives().clone(),
        orig.tie().clone(),
        orig.priorities().clone(),
        orig.annotations().clone(),
    );
    if !orig.families().is_empty()
        && let Ok(with_fam) = tightened.clone().with_families(orig.families().clone())
    {
        tightened = with_fam;
    }

    Some(tightened)
}
