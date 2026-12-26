//! Entry into the epoch tree search from a completed Node 0.

use std::sync::Arc;

use milp_core::{clock, exec, space};
use milp_cuts::pool;
use milp_heur::{self as heur, verify};
use milp_model::kernel::{cert_policy, metrics};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::records;
use super::root_helpers;
use super::root_stage;
use super::slice_policy;
use super::tree_loop;
use crate::branch::{self, pseudocost, state};
use crate::{self as search, barrier, clock_merge, commit, restart, root};

/// Live LP the root hands to worker 0, with the cut rows it carries.
type RootWorkerLp = (Box<session::LpSession>, Vec<pool::WorkerCutRecord>);

/// Seeds the tree state from a ready root, restarts the root at once when its fixings already
/// warrant it, and runs the tree search loop.
pub(super) fn enter_tree_search(
    data: root_stage::ReadyForTreeData,
    env: tree_loop::TreeResumeEnv<'_>,
    execution: &exec::Execution,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let root_stage::ReadyForTreeData {
        ready,
        context,
        accounting,
    } = data;
    let root_stage::ReadyAccounting {
        prior_metrics,
        prior_heur,
        mut global_clock,
        mut global_metrics,
        mut heur_scheduler,
        mut heur_delta,
        #[cfg(feature = "vipr")]
        vipr_recorder,
    } = accounting;
    let prior = records::PriorTreeState {
        metrics: prior_metrics,
        heur: prior_heur,
        #[cfg(feature = "vipr")]
        vipr_recorder,
    };
    let mut tree = build_tree_state(
        ready,
        context,
        prior,
        env.mip_policy,
        execution,
        (&mut global_clock, &mut global_metrics),
    )?;
    if tree.ctx_arc.symmetry.is_some() {
        emit_root_lex_cuts(
            &mut tree,
            env.mip_policy,
            &mut global_clock,
            &mut global_metrics,
        );
    }

    let initial_restart = if restart::should_restart_at_tree_entry(
        &tree.coord,
        &tree.ctx_arc,
        env.mip_policy,
        tree.restart.restarts_done,
    ) {
        root_helpers::run_root_restart(
            &mut tree,
            None,
            &env,
            super::SearchAccounting {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer,
            },
        )?
    } else {
        slice_policy::RestartStep::Continue
    };

    tree_loop::run_tree_search_loop(
        tree,
        initial_restart,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}

/// Assembles the coordinator, workers, steering, and restart monitor of a fresh tree.
fn build_tree_state(
    ready: root::RootReadyState,
    context: root_stage::ReadyContext,
    prior: records::PriorTreeState,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Result<super::ResumableTreeState, search::SearchError> {
    let root::RootReadyState {
        mut model,
        frontier,
        mut bounds,
        handoff,
        completion,
    } = ready;
    let ctx_arc = Arc::clone(&context.ctx_arc);
    let initial_postsolve = Arc::clone(&context.initial_postsolve);
    let initial_root_dual = bounds.best_dual_bound.clone();
    let candidate_ray = bounds.candidate_ray.take();
    let (mut coord, carried_steering) = seed_coordinator(
        bounds,
        (frontier, model.root_primals.take()),
        context,
        mip_policy,
        (&mut *global_clock, &mut *global_metrics),
    );
    coord.primal_dual.candidate_ray = candidate_ray;
    if coord.primal_dual.incumbent.is_some() {
        let _ = commit::verify::apply_incumbent_reduced_cost_fixings(
            &mut coord,
            &ctx_arc,
            mip_policy,
            model.root_reduced_costs.as_ref(),
        );
    }

    let barrier_runner = start_workers(
        &ctx_arc,
        &model,
        (handoff.initial_worker0_lp, handoff.zero_root_flags),
        completion,
        mip_policy,
        execution,
    )?;

    let mut steering = pseudocost::SteeringTable::new();
    if let Some(ref pending) = carried_steering {
        steering.apply_pending(pending);
    }
    barrier_runner.sync_steering(&mut steering);

    let lifetime_sub_ticks = |phase| {
        prior
            .metrics
            .phase_sub_ticks(phase)
            .saturating_add(global_metrics.phase_sub_ticks(phase))
    };
    let sub_mip_sub_ticks = lifetime_sub_ticks(metrics::Phase::SubMip);
    let monitor = restart::RestartMonitor::new(
        lifetime_sub_ticks(metrics::Phase::NodeLp),
        coord.primal_dual.best_dual_bound.as_ref(),
        coord.primal_dual.incumbent.as_ref(),
    );
    let certifies =
        cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate;
    let deferred_polish =
        model
            .root_basis
            .as_ref()
            .filter(|_| !certifies)
            .map(|bas| super::DeferredRootPolish {
                lowered: model.lowered,
                basis: bas.clone(),
                deltas: handoff.root_deltas,
                cuts: handoff.root_cuts,
            });

    Ok(super::ResumableTreeState {
        ctx_arc,
        coord,
        barrier_runner,
        steering,
        root: records::RootCarryover {
            basis: model.root_basis,
            deferred_polish,
            initial_postsolve,
            initial_root_dual,
            sub_mip_sub_ticks,
        },
        rc_handoff: records::ReducedCostHandoff {
            root: model.root_reduced_costs,
            entry: None,
        },
        symmetry: records::SymmetryRuntime::default(),
        restart: records::RestartRuntime {
            restarts_done: 0,
            monitor,
            pending_root: None,
        },
        prior,
    })
}

/// Starts the epoch workers on the root basis, handing worker 0 the root's live LP and its
/// completion account.
fn start_workers(
    ctx: &Arc<state::LevelContext>,
    model: &root::types::RootModelState,
    (initial_worker0_lp, zero_root_flags): (Option<RootWorkerLp>, bool),
    completion: verify::CompletionAccount,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
) -> Result<barrier::BarrierRunner, search::SearchError> {
    let mut barrier_runner = barrier::BarrierRunner::new_with_lowered(
        execution.clone(),
        execution.next_solve_id(),
        ctx,
        Arc::clone(&model.lowered),
        model.root_basis.as_ref(),
        mip_policy,
        0,
    )?;
    if let Some((init_lp, init_cuts)) = initial_worker0_lp {
        barrier_runner = barrier_runner.with_initial_worker0_lp(init_lp, init_cuts);
    }
    barrier_runner = barrier_runner.with_root_completion(completion);
    if zero_root_flags {
        barrier_runner.reset_root_cut_flags(mip_policy.cuts.strategy);
    }

    Ok(barrier_runner)
}

/// Seeds the coordinator with the root's incumbents and bound and the level's carried tables,
/// returning the carried pseudocosts that also seed the steering table.
fn seed_coordinator(
    bounds: root::types::RootPrimalDual,
    (frontier, root_primals): (branch::store::FrontierQueue, Option<Vec<f64>>),
    context: root_stage::ReadyContext,
    mip_policy: &policy::MipPolicy,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> (
    commit::CoordinatorState,
    Option<pseudocost::PendingPseudocostUpdates>,
) {
    let input = context.input;
    let mut clone_state = input.clone_state;
    let incumbent_kernel_pool = crush_root_incumbents(&context.ctx_arc, &bounds);
    let mut carry_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    super::cut_carry::retire_unused(
        &mut clone_state.carried_cuts,
        clone_state.carried_below,
        &mut carry_clk,
    );
    let spent = clock_merge::merge_pending(&mut carry_clk, global_clock);
    global_metrics.record_phase(metrics::Phase::RestartLexHandoff, spent);
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: *mip_policy,
        frontier,
        cut_pool: clone_state.carried_cuts,
        fixings: context.fixings_table,
        incumbent: bounds.incumbent,
        incumbent_kernel_pool,
        best_dual_bound: bounds.best_dual_bound,
        held_limits: input.exact_held,
        root_primals,
    });
    coord.primal_dual.held_level_ids = input
        .held_limits
        .iter()
        .map(space::hold::Hold::level)
        .collect();
    if clone_state.carried_clauses.unit_count() > 0
        || clone_state.carried_clauses.live_multi_count() > 0
    {
        coord.tables.replace_clauses(clone_state.carried_clauses);
    }
    super::restore_carried_pseudocosts(
        &mut coord,
        context.carried_pseudocost_table,
        clone_state.carried_pseudocosts.as_ref(),
        mip_policy,
    );
    if !context.carried_orig_fixings.is_empty() {
        coord.fixings.orig_fixings = context.carried_orig_fixings;
    }

    (coord, clone_state.carried_pseudocosts)
}

/// Root incumbents restated in the reduced columns, the best one last.
fn crush_root_incumbents(
    ctx: &state::LevelContext,
    bounds: &root::types::RootPrimalDual,
) -> Vec<heur::PrimalCandidate> {
    bounds
        .verified_incumbents
        .iter()
        .chain(&bounds.incumbent)
        .filter_map(|inc| commit::crush_incumbent_for_pool(ctx, inc))
        .collect()
}

/// Emits the static lex cuts of the root's symmetries, charged to conflict propagation.
fn emit_root_lex_cuts(
    tree: &mut super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) {
    let mut root_sym_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    root_helpers::emit_static_lex_cuts_into_coord(
        &mut tree.coord,
        &tree.ctx_arc,
        mip_policy,
        &mut root_sym_clk,
    );
    let sd = root_sym_clk.take_delta();
    global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
    global_clock.merge_deltas([sd]);
    tree.symmetry.lex_cuts = super::StaticLexEmission::Emitted;
}
