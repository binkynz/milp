//! Post-loop tree search finalization, ray certification, and early-exit result construction.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::lp_bridge::basis;
use milp_model::policy;
use milp_presolve::postsolve;

use crate as search;
use crate::branch::{reduced_costs, state, store};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{commit, coordinator};

/// Remaps every node in a restarted root's frontier into `node_allocator`'s epoch while
/// preserving non-root `depth`, `parent`, `lineage` ancestry sharing, and `last_branch_col`.
pub(super) fn remap_restarted_frontier(
    mut frontier: store::FrontierQueue,
    node_allocator: &mut store::NodeAllocator,
    generation: u64,
    selection: policy::NodeSelectionPolicy,
) -> store::FrontierQueue {
    let mut restarted_frontier = store::FrontierQueue::new(selection);
    let mut id_map: BTreeMap<space::node::NodeId, space::node::NodeId> = BTreeMap::new();
    let mut remap_id = |old: space::node::NodeId| -> space::node::NodeId {
        *id_map
            .entry(old)
            .or_insert_with(|| node_allocator.next_id())
    };
    while let Some(node) = frontier.pop_next() {
        let mut tree = node.tree;
        let fresh_id = remap_id(node.id);
        let mut rebuilt_lineage = space::node::Lineage::default();
        for old_lin_id in tree.lineage.ids() {
            let mapped_id = remap_id(old_lin_id);
            rebuilt_lineage = if rebuilt_lineage.is_empty() {
                space::node::Lineage::root(mapped_id)
            } else {
                rebuilt_lineage.child(mapped_id)
            };
        }
        if rebuilt_lineage.is_empty() {
            rebuilt_lineage = space::node::Lineage::root(fresh_id);
        }
        tree.generation = generation;
        tree.parent = tree.parent.map(&mut remap_id);
        tree.lineage = rebuilt_lineage;
        let mut fresh = store::StoredNode::new(fresh_id, tree, node.bound, node.payload.deltas);
        fresh.payload.basis = node.payload.basis;
        fresh.payload.branch_lp_value = node.payload.branch_lp_value;
        fresh.payload.completion_basis = node.payload.completion_basis;
        restarted_frontier.push(fresh);
    }

    restarted_frontier
}

/// Constructs an unsettled early stop [`coordinator::SingleLevelResult`] without running Node 0.
pub(crate) fn finalize_early_result(
    active_level: problem::objective::LevelId,
    status: search::SolveStatus,
    input: coordinator::SingleLevelInput,
    heur_delta: heur::scheduler::SchedulerDelta,
    global_metrics: metrics::Metrics,
    global_clock: &clock::GlobalClock,
    cert_pol: cert_policy::CertificationPolicy,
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
        carryover: coordinator::records::LevelCarryover {
            final_basis: input.clone_state.carried_basis,
            surviving_cuts: input.clone_state.carried_cuts,
            surviving_clauses: input.clone_state.carried_clauses,
            surviving_fixings: input.clone_state.carried_fixings,
            surviving_pseudocosts: input.clone_state.carried_pseudocosts,
            root_postsolve: None,
            root_reduced_costs: None,
            cached_reduced: None,
        },
        heur_delta,
        telemetry: coordinator::records::LevelTelemetry {
            metrics: global_metrics,
            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
            cumulative_stats: global_clock.cumulative_stats(),
        },
        cert: coordinator::records::LevelCertResult {
            vipr_status: if cert_pol.emit_vipr_certificate {
                crate::ViprStatus::NotProven
            } else {
                crate::ViprStatus::NotRequested
            },
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        },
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

/// Explicit reason the tree search loop exited prior to natural frontier exhaustion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TreeExit {
    /// A restart or root step proved the working formulation infeasible.
    Infeasible,
    /// A restarted root reported an unbounded ray that still requires original-space certification.
    Unbounded,
    /// Execution stopped on a budget, memory limit, cancellation, or fault reason.
    Stopped(clock::StopReason),
}

/// Root-stage artifacts carried from root solving into post-loop tree finalization.
pub(crate) struct TreeRootState {
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    /// Safe dual bound of the root relaxation the tree searched, `None` if none was proven.
    pub(crate) dual_bound: Option<number::Rational>,
}

/// Bundles post-loop finalization inputs building [`coordinator::SingleLevelResult`].
pub(crate) struct TreeFinalizeInput<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    #[cfg(feature = "vipr")]
    pub(crate) prob: &'a problem::Problem,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) root: TreeRootState,
    pub(crate) exit: Option<TreeExit>,
    /// Candidate linear recession ray detected at the root prior to tree search.
    pub(crate) candidate_ray: Option<proof::Ray>,
    #[cfg(not(feature = "vipr"))]
    pub(crate) cert_pol: cert_policy::CertificationPolicy,
    pub(crate) table_retention: TableRetention,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Confirms an optimum the exhausted tree claims. Whenever any leaf closed without a confirmed
/// dual bound (or no safe root/global dual bound was established), the tree's leaves may have
/// closed on 2^53 steering stand-ins: only a recession ray verified at the incumbent proves
/// `Unbounded`, and any `Bounded` or `Undecided` recession result stops the solve cleanly with
/// no dual bound (never claiming `Optimal`).
fn resolve_exhausted_open_bound(
    input: &TreeFinalizeInput<'_>,
    status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
    coord: &mut commit::CoordinatorState,
    global_clock: &mut clock::GlobalClock,
) -> Result<(search::SolveStatus, Option<proof::Ray>), search::SearchError> {
    if status == search::SolveStatus::Infeasible && coord.has_unproved_leaf_closure() {
        return Ok((
            commit::strict_anytime_stop_status(incumbent, clock::StopReason::Fault),
            None,
        ));
    }
    if status != search::SolveStatus::Optimal
        || (!coord.has_unproved_leaf_closure()
            && (input.root.dual_bound.is_some() || coord.primal_dual.best_dual_bound.is_some()))
    {
        return Ok((status, None));
    }
    let orig_prob = &input.ctx.problems.original_problem;
    let base_pt = incumbent.map(|inc| inc.point.values.as_slice());
    let held_levels = proof::HeldLevels::Only(&coord.primal_dual.held_level_ids);
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        input.mip_policy.execution.family_weights(),
    );
    let recession_res = search::recession::settle_at_with_held_levels(
        orig_prob,
        input.active_level,
        base_pt,
        held_levels,
        input.mip_policy,
        input.cancel,
        &mut clk,
    );
    global_clock.merge_deltas([clk.take_delta()]);
    let recession = recession_res?;
    Ok(match recession {
        search::recession::Recession::Ray(ray) => {
            let valid_at_orig = base_pt.is_some()
                || !search::recession::has_unfixed_indicators_or_families(orig_prob);
            if incumbent.is_some() && valid_at_orig {
                coord.primal_dual.best_dual_bound = None;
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
    })
}

fn certify_candidate_ray(
    input: &TreeFinalizeInput<'_>,
    cand_ray: Option<&proof::Ray>,
    incumbent: Option<&search::IncumbentRecord>,
    coord: &mut commit::CoordinatorState,
    global_clock: &mut clock::GlobalClock,
) -> Result<Result<proof::Ray, clock::StopReason>, search::SearchError> {
    let base_pt = incumbent.map(|inc| inc.point.values.as_slice());
    let mut ray_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        input.mip_policy.execution.family_weights(),
    );
    let res = search::pure_lp::ray::original_ray_at_with_held_levels(
        cand_ray.cloned(),
        &input.ctx.problems.original_problem,
        input.active_level,
        proof::HeldLevels::Only(&coord.primal_dual.held_level_ids),
        base_pt,
        (input.mip_policy, input.cancel),
        &mut ray_clk,
    );
    global_clock.merge_deltas([ray_clk.take_delta()]);
    res
}

fn resolve_ray_status(
    input: &TreeFinalizeInput<'_>,
    incumbent: Option<&search::IncumbentRecord>,
    coord: &mut commit::CoordinatorState,
    global_clock: &mut clock::GlobalClock,
) -> Result<(search::SolveStatus, Option<proof::Ray>), search::SearchError> {
    let orig_prob = &input.ctx.problems.original_problem;
    let valid_at_orig =
        incumbent.is_some() || !search::recession::has_unfixed_indicators_or_families(orig_prob);
    Ok(
        match certify_candidate_ray(
            input,
            input.candidate_ray.as_ref(),
            incumbent,
            coord,
            global_clock,
        )? {
            Ok(r) if incumbent.is_some() && valid_at_orig => {
                coord.primal_dual.best_dual_bound = None;
                (search::SolveStatus::Unbounded, Some(r))
            }
            Ok(r) if incumbent.is_none() => (search::SolveStatus::InfeasibleOrUnbounded, Some(r)),
            Ok(_) => (
                commit::strict_anytime_stop_status(incumbent, clock::StopReason::Fault),
                None,
            ),
            Err(reason) => (commit::strict_anytime_stop_status(incumbent, reason), None),
        },
    )
}

/// Polishes final incumbent, builds optimality/VIPR witnesses, and constructs [`coordinator::SingleLevelResult`].
pub(crate) fn finalize_tree_search(
    input: TreeFinalizeInput<'_>,
    mut coord: commit::CoordinatorState,
    mut global_clock: clock::GlobalClock,
    mut global_metrics: metrics::Metrics,
    heur: (
        heur::scheduler::HeurScheduler,
        heur::scheduler::SchedulerDelta,
    ),
    #[cfg(feature = "vipr")] vipr_recorder: Option<&mut vipr_bridge::TreeViprState>,
    observer: &mut dyn search::SearchObserver,
) -> Result<coordinator::SingleLevelResult, search::SearchError> {
    let (mut heur_scheduler, mut heur_delta) = heur;
    let polished_inc = commit::polish::maybe_run_polish(commit::polish::PolishCallContext {
        ctx: input.ctx,
        mip_policy: input.mip_policy,
        current_incumbent: coord.primal_dual.incumbent.take(),
        held_limits: &coord.primal_dual.held_limits,
        best_dual: coord.primal_dual.best_dual_bound.as_ref(),
        global_metrics: &mut global_metrics,
        solutions_found: coord.primal_dual.solutions_found,
        global_clock: &mut global_clock,
        heur_scheduler: &mut heur_scheduler,
        heur_delta: &mut heur_delta,
        cancel: input.cancel,
        observer,
    });

    let (final_status, ray) = match input.exit {
        Some(TreeExit::Infeasible) => (search::SolveStatus::Infeasible, None),
        Some(TreeExit::Unbounded) => {
            resolve_ray_status(&input, polished_inc.as_ref(), &mut coord, &mut global_clock)?
        }
        Some(TreeExit::Stopped(reason)) => {
            let base = commit::strict_anytime_stop_status(polished_inc.as_ref(), reason);
            if reason != clock::StopReason::Cancelled
                && let Some(ref cand_ray) = input.candidate_ray
                && let Ok(orig_ray) = certify_candidate_ray(
                    &input,
                    Some(cand_ray),
                    polished_inc.as_ref(),
                    &mut coord,
                    &mut global_clock,
                )?
            {
                if polished_inc.is_some() {
                    coord.primal_dual.best_dual_bound = None;
                    (search::SolveStatus::Unbounded, Some(orig_ray))
                } else {
                    (search::SolveStatus::InfeasibleOrUnbounded, Some(orig_ray))
                }
            } else {
                (base, None)
            }
        }
        None => {
            let status = if polished_inc.is_some() {
                search::SolveStatus::Optimal
            } else {
                search::SolveStatus::Infeasible
            };
            resolve_exhausted_open_bound(
                &input,
                status,
                polished_inc.as_ref(),
                &mut coord,
                &mut global_clock,
            )?
        }
    };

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
        commit::verify::build_opt_witness(
            &input.ctx.problems.original_problem,
            inc,
            input.active_level,
        )
    } else {
        None
    };

    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = vipr_bridge::finalize_tree_vipr_state(
        vipr_recorder,
        input.prob,
        input.active_level,
        input.mip_policy,
        final_status,
        polished_inc.as_ref(),
        &mut global_clock,
    )?;
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if input.cert_pol.emit_vipr_certificate {
        crate::ViprStatus::NotProven
    } else {
        crate::ViprStatus::NotRequested
    };

    let best_inc_val = polished_inc.as_ref().map(|i| i.point.objective.clone());
    let final_dual = if final_status == search::SolveStatus::Optimal {
        best_inc_val.clone().or(coord.primal_dual.best_dual_bound)
    } else {
        coord.primal_dual.best_dual_bound
    };

    let keep_reduced = match input.table_retention {
        TableRetention::PreserveWorkingSpace => true,
        TableRetention::OnlyWhenIdentity => {
            input.ctx.problems.postsolve.is_identity() && coord.fixings.orig_fixings.is_empty()
        }
    };
    let cached_reduced = Some(coordinator::CachedReducedState {
        ctx: Arc::clone(input.ctx),
        pseudocost_table: keep_reduced.then_some(coord.tables.pseudocosts.table),
        orig_fixings: if keep_reduced {
            coord.fixings.orig_fixings
        } else {
            Vec::new()
        },
    });
    let (final_basis, surviving_cuts, surviving_clauses, surviving_fixings, surviving_pseudocosts) =
        if keep_reduced {
            (
                input.root.basis,
                Arc::unwrap_or_clone(coord.tables.cuts.table),
                Arc::unwrap_or_clone(coord.tables.clauses.table),
                coord.fixings.table.active_slice(input.active_level, None),
                Some(coord.tables.pending_pseudocosts),
            )
        } else {
            let mut cleared_cuts = Arc::unwrap_or_clone(coord.tables.cuts.table);
            cleared_cuts.clear();
            let mut cleared_clauses = Arc::unwrap_or_clone(coord.tables.clauses.table);
            cleared_clauses.clear();
            (None, cleared_cuts, cleared_clauses, Vec::new(), None)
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
        carryover: coordinator::records::LevelCarryover {
            final_basis,
            surviving_cuts,
            surviving_clauses,
            surviving_fixings,
            surviving_pseudocosts,
            root_postsolve: input.root.postsolve,
            root_reduced_costs: input.root.reduced_costs,
            cached_reduced,
        },
        heur_delta,
        telemetry: coordinator::records::LevelTelemetry {
            metrics: global_metrics,
            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
            cumulative_stats: global_clock.cumulative_stats(),
        },
        cert: coordinator::records::LevelCertResult {
            vipr_status,
            #[cfg(feature = "vipr")]
            vipr_proof,
        },
    })
}

/// Returns `true` when restarts are permitted under the active policy, frontier, and restart cap.
pub(super) fn restart_allowed(
    coord: &commit::CoordinatorState,
    mip_policy: &policy::MipPolicy,
    restarts_done: u32,
) -> bool {
    mip_policy.execution.restart_rule != policy::RestartRule::Off
        && !cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate
        && !coord.tree.frontier.is_empty()
        && restarts_done < mip_policy.search.epoch.restart.max_restarts.get()
}

/// Classifies the global fixings committed since the last restart.
pub(super) fn fixing_restart_decision(
    coord: &commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    initial_dual: Option<&number::Rational>,
    total_valid_fixings: usize,
) -> super::RestartDecision {
    let prob = &ctx.problems.problem;
    let valid_fixings = total_valid_fixings.saturating_sub(coord.restart.fixings_at_restart);
    let total_cols = prob.columns().len().max(1);
    let fixing_ratio_pm =
        u32::try_from(valid_fixings.saturating_mul(1_000) / total_cols).unwrap_or(1_000);

    let par_pol = &mip_policy.search.par_root;
    let high_fixings = fixing_ratio_pm >= par_pol.restart_fixing_ratio_per_mille.get()
        || (fixing_ratio_pm >= par_pol.restart_fixing_minor_per_mille.get()
            && valid_fixings >= par_pol.restart_fixing_minor_offset.get() as usize);
    let progress_pm = mip_policy.search.epoch.restart.progress_per_mille.get();
    let dual_progress_met = match (
        initial_dual,
        &coord.primal_dual.best_dual_bound,
        &coord.primal_dual.incumbent,
    ) {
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
        super::RestartDecision::RestartRoot
    } else if valid_fixings > 0
        && (high_fixings
            || super::execute::eq_row_ratio_pm(prob)
                >= mip_policy.search.epoch.restart.eq_ratio_per_mille.get())
    {
        super::RestartDecision::CleanFrontier
    } else {
        super::RestartDecision::None
    }
}
