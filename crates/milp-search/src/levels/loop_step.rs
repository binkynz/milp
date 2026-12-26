//! Per-level block-pass scheduling and execution for the lexicographic driver.

use std::ops::ControlFlow;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::{clock, exec, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{estimate, metrics};
use milp_model::{ablation, policy};

use super::decompose;
use super::reassemble;
use crate as search;
use crate::branch::close_reason;
use crate::{coordinator, holds, level_events, restart, vipr_bridge};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockPass {
    RootInit,
    TreeQuantum(Option<u64>),
}

// Fixed work-limit-independent RootInit + geometric tree quantum schedule across decoupled
// blocks ensures strict L / 2*L / Unlimited prefix determinism without starving later blocks.
const MULTI_BLOCK_PASSES: [BlockPass; 11] = [
    BlockPass::RootInit,
    BlockPass::TreeQuantum(Some(4)),
    BlockPass::TreeQuantum(Some(8)),
    BlockPass::TreeQuantum(Some(16)),
    BlockPass::TreeQuantum(Some(32)),
    BlockPass::TreeQuantum(Some(64)),
    BlockPass::TreeQuantum(Some(128)),
    BlockPass::TreeQuantum(Some(256)),
    BlockPass::TreeQuantum(Some(512)),
    BlockPass::TreeQuantum(Some(1_024)),
    BlockPass::TreeQuantum(None),
];
const SINGLE_BLOCK_PASSES: [BlockPass; 1] = [BlockPass::TreeQuantum(None)];

pub(super) struct LevelRunContext<'a> {
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) level_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) lvl_idx: usize,
    pub(super) lvl_id: problem::objective::LevelId,
    pub(super) fixed_offset_here: i128,
    pub(super) initial_prep_sub_ticks: u64,
    pub(super) single_unmapped_parent: bool,
}

pub(super) struct LevelAccumulators {
    pub(super) cumulative_sub_ticks: u64,
    pub(super) cumulative_stats: clock::UnweightedStats,
    pub(super) total_metrics: metrics::Metrics,
    pub(super) total_closes: close_reason::CloseCounts,
    pub(super) total_heur: heur::scheduler::HeurScheduler,
    pub(super) final_ray: Option<proof::Ray>,
    pub(super) final_opt: Option<proof::Optimality>,
    pub(super) final_vipr_status: crate::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(super) final_vipr_proof: Option<cert::EmittedProof>,
    #[cfg(feature = "vipr")]
    pub(super) level_vipr_proofs: Vec<(
        problem::objective::LevelId,
        crate::ViprStatus,
        Option<cert::EmittedProof>,
    )>,
}

impl LevelAccumulators {
    /// Starts from the work spent building the blocks.
    pub(super) fn new(
        env: &super::LevelsEnv<'_>,
        prep_stats: clock::UnweightedStats,
        ablation: &ablation::AblationOverrides,
    ) -> Self {
        let mut total_metrics = metrics::Metrics::new();
        if env.initial_prep_sub_ticks > 0 {
            total_metrics.record_phase(metrics::Phase::Presolve, env.initial_prep_sub_ticks);
        }
        let mut total_heur = heur::scheduler::HeurScheduler::from_heur_policy(&env.mip_policy.heur);
        total_heur.set_ablation_overrides(ablation.clone());
        Self {
            cumulative_sub_ticks: env.initial_prep_sub_ticks,
            cumulative_stats: prep_stats,
            total_metrics,
            total_closes: close_reason::CloseCounts::default(),
            total_heur,
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::with_capacity(env.level_defs.len()),
        }
    }

    /// Adds one slice's work, counters and heuristic statistics.
    fn absorb_slice(&mut self, res: &coordinator::SingleLevelResult) {
        self.cumulative_sub_ticks = res.telemetry.cumulative_sub_ticks;
        self.cumulative_stats = res.telemetry.cumulative_stats;
        super::merge_counters(&mut self.total_metrics, &res.telemetry.metrics);
        self.total_closes.merge(&res.telemetry.closes);
        self.total_heur.merge_delta(&res.heur_delta);
    }

    /// Folds in the certification result of one slice of level `lvl_id`.
    fn absorb_cert(
        &mut self,
        #[cfg(feature = "vipr")] lvl_id: problem::objective::LevelId,
        cert: coordinator::records::LevelCertResult,
    ) {
        self.final_vipr_status =
            vipr_bridge::combine_vipr_status(self.final_vipr_status, cert.vipr_status);
        #[cfg(feature = "vipr")]
        {
            if cert.vipr_proof.is_some() {
                self.final_vipr_proof = cert.vipr_proof.clone();
            }
            vipr_bridge::record_level_vipr(
                &mut self.level_vipr_proofs,
                lvl_id,
                cert.vipr_status,
                cert.vipr_proof,
            );
        }
    }
}

pub(super) enum LevelPassStatus {
    AllOptimal,
    Infeasible,
    Unbounded {
        stop_reason: Option<clock::StopReason>,
    },
    InfeasibleOrUnbounded {
        stop_reason: Option<clock::StopReason>,
    },
    Stopped {
        reason: clock::StopReason,
    },
}

impl LevelPassStatus {
    pub(super) const fn is_all_optimal(&self) -> bool {
        matches!(self, Self::AllOptimal)
    }

    pub(super) const fn stop_reason(&self) -> Option<clock::StopReason> {
        match *self {
            Self::AllOptimal | Self::Infeasible => None,
            Self::Unbounded { stop_reason } | Self::InfeasibleOrUnbounded { stop_reason } => {
                stop_reason
            }
            Self::Stopped { reason } => Some(reason),
        }
    }
}

pub(super) struct LevelPassResult {
    pub(super) block_readings: Vec<Option<number::Rational>>,
    pub(super) block_duals: Vec<Option<number::Rational>>,
    pub(super) block_unbounded: Vec<bool>,
    pub(super) status: LevelPassStatus,
    pub(super) level_nodes: u64,
    pub(super) level_work: u64,
}

/// Cumulative work (in sub-ticks) at which a level must stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LimitState {
    /// The nearer execution limit of the solve's and the level's policy.
    exec_cap: Option<u64>,
    /// The level's own work limit, counted from its start.
    level_cap: Option<u64>,
}

impl LimitState {
    fn new(
        mip_policy: &policy::MipPolicy,
        level_policy: &policy::MipPolicy,
        level_start: u64,
    ) -> LimitState {
        let exec = |policy: &policy::MipPolicy| {
            let limit = policy.execution.work_limit;
            limit.map(policy::DetBudget::sub_ticks)
        };
        let level = level_policy.search.budgets.level_work_limit;
        LimitState {
            exec_cap: nearer(exec(mip_policy), exec(level_policy)),
            level_cap: level.map(|limit| level_start.saturating_add(limit.sub_ticks())),
        }
    }

    fn hard_cap(self) -> Option<u64> {
        nearer(self.exec_cap, self.level_cap)
    }

    fn reached(self, cumulative: u64) -> bool {
        self.hard_cap().is_some_and(|cap| cumulative >= cap)
    }

    /// The level limit of a slice starting at `cumulative`.
    fn level_left(self, cumulative: u64) -> Option<policy::DetBudget> {
        self.level_cap
            .map(|cap| policy::DetBudget::from_sub_ticks(cap.saturating_sub(cumulative).max(1)))
    }
}

fn nearer(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a.into_iter().chain(b).min()
}

/// What the passes over one level's blocks have found so far, indexed by block where plural.
struct LevelProgress {
    readings: Vec<Option<number::Rational>>,
    duals: Vec<Option<number::Rational>>,
    unbounded: Vec<bool>,
    inf_or_unb: Vec<bool>,
    any_infeasible: bool,
    any_unbounded: bool,
    any_inf_or_unb: bool,
    stop_reason: Option<clock::StopReason>,
    nodes: u64,
    work: u64,
    /// Progress of the last closed tree, recorded only once the whole level closes.
    closed_tree: Option<estimate::TreeProgress>,
}

impl LevelProgress {
    fn new(num_blocks: usize, work: u64) -> Self {
        Self {
            readings: vec![None; num_blocks],
            duals: vec![None; num_blocks],
            unbounded: vec![false; num_blocks],
            inf_or_unb: vec![false; num_blocks],
            any_infeasible: false,
            any_unbounded: false,
            any_inf_or_unb: false,
            stop_reason: None,
            nodes: 0,
            work,
            closed_tree: None,
        }
    }

    /// Returns `true` when `block`, at `b_idx`, needs no further slice on this level.
    fn is_done(&self, b_idx: usize, block: &super::ActiveBlock) -> bool {
        block.settled_optimal
            || self.unbounded.get(b_idx).copied().unwrap_or(false)
            || self.inf_or_unb.get(b_idx).copied().unwrap_or(false)
    }

    /// Keeps the better of the known and the slice's incumbent and dual bound for `block`.
    fn record_bounds(
        &mut self,
        b_idx: usize,
        block: &mut super::ActiveBlock,
        outcome: &search::LevelOutcome,
    ) {
        if let Some(ref inc) = outcome.best_incumbent
            && let Some(slot) = self.readings.get_mut(b_idx)
            && slot.as_ref().is_none_or(|old| inc < old)
        {
            *slot = Some(inc.clone());
            block.last_reading = Some(inc.clone());
        }
        if let Some(ref db) = outcome.best_dual_bound
            && let Some(slot) = self.duals.get_mut(b_idx)
            && slot.as_ref().is_none_or(|old| db > old)
        {
            *slot = Some(db.clone());
        }
    }

    fn status(&self, blocks: &[super::ActiveBlock]) -> LevelPassStatus {
        if self.any_infeasible {
            LevelPassStatus::Infeasible
        } else if self.any_unbounded {
            LevelPassStatus::Unbounded {
                stop_reason: self.stop_reason,
            }
        } else if self.any_inf_or_unb {
            LevelPassStatus::InfeasibleOrUnbounded {
                stop_reason: self.stop_reason,
            }
        } else if let Some(reason) = self.stop_reason {
            LevelPassStatus::Stopped { reason }
        } else if blocks.iter().all(|b| b.settled_optimal) {
            LevelPassStatus::AllOptimal
        } else {
            LevelPassStatus::Stopped {
                reason: clock::StopReason::WorkLimit,
            }
        }
    }
}

pub(super) fn run_level_block_passes(
    ctx: &LevelRunContext<'_>,
    blocks: &mut [super::ActiveBlock],
    acc: &mut LevelAccumulators,
    observer: &mut dyn search::SearchObserver,
) -> Result<LevelPassResult, search::SearchError> {
    let num_blocks = blocks.len();
    let prior_work = if ctx.lvl_idx == 0 {
        ctx.initial_prep_sub_ticks
    } else {
        0_u64
    };
    let mut progress = LevelProgress::new(num_blocks, prior_work);
    let mut level_events =
        level_events::LevelEvents::new(ctx.lvl_id, ctx.fixed_offset_here, num_blocks);
    level_events.settle_fixed(observer, acc.cumulative_sub_ticks);
    let limits = LimitState::new(ctx.mip_policy, ctx.level_policy, acc.cumulative_sub_ticks);

    for block in blocks.iter_mut() {
        block.settled_optimal = false;
        block.last_reading = None;
        block.last_postsolve = None;
        block.last_reduced_costs = None;
        block.cached_reduced = None;
        block.resumable = None;
    }

    let passes: &[BlockPass] = if num_blocks > 1 {
        &MULTI_BLOCK_PASSES
    } else {
        &SINGLE_BLOCK_PASSES
    };
    'passes: for &pass in passes {
        for (b_idx, block) in blocks.iter_mut().enumerate() {
            if progress.is_done(b_idx, block) {
                continue;
            }
            let turn = BlockTurn {
                ctx,
                limits,
                pass,
                b_idx,
            };
            let flow = turn.run(block, &mut progress, acc, &mut level_events, observer)?;
            if flow.is_break() {
                break 'passes;
            }
        }
        if blocks
            .iter()
            .enumerate()
            .all(|(b_idx, block)| progress.is_done(b_idx, block))
        {
            break;
        }
    }

    let status = progress.status(blocks);
    if matches!(
        status,
        LevelPassStatus::AllOptimal | LevelPassStatus::Infeasible
    ) && let Some(tp) = progress.closed_tree
    {
        acc.total_metrics.record_tree_progress(tp);
    }

    Ok(LevelPassResult {
        block_readings: progress.readings,
        block_duals: progress.duals,
        block_unbounded: progress.unbounded,
        status,
        level_nodes: progress.nodes,
        level_work: progress.work,
    })
}

/// One block's slice within a pass over the level.
struct BlockTurn<'a> {
    ctx: &'a LevelRunContext<'a>,
    limits: LimitState,
    pass: BlockPass,
    b_idx: usize,
}

impl BlockTurn<'_> {
    /// Solves one slice of `block` and folds its result in, breaking when the level must stop.
    fn run(
        &self,
        block: &mut super::ActiveBlock,
        progress: &mut LevelProgress,
        acc: &mut LevelAccumulators,
        level_events: &mut level_events::LevelEvents,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<ControlFlow<()>, search::SearchError> {
        let Self {
            ctx, limits, b_idx, ..
        } = *self;
        if clock::CancelToken::any_cancelled(ctx.cancel) {
            progress.stop_reason = Some(clock::StopReason::Cancelled);
            return Ok(ControlFlow::Break(()));
        }
        if limits.reached(acc.cumulative_sub_ticks) {
            progress.stop_reason = progress.stop_reason.or(Some(clock::StopReason::WorkLimit));
            return Ok(ControlFlow::Break(()));
        }

        let (phase_mode, slice_policy, hard_hit_possible) = slice_policy_for_pass(
            self.pass,
            block,
            ctx.level_policy,
            acc.cumulative_sub_ticks,
            limits,
        );
        let input = slice_input(ctx.lvl_id, block, acc)?;
        let controlled = coordinator::solve_single_level_with_control(
            input,
            coordinator::SliceControl {
                mode: phase_mode,
                cached_reduced: block.cached_reduced.take(),
                table_retention: restart::finalize::TableRetention::PreserveWorkingSpace,
                resumable: block.resumable.take(),
            },
            &slice_policy,
            ctx.execution,
            ctx.cancel,
            &mut level_events.scope(&mut *observer, b_idx),
        )?;
        block.resumable = controlled.resumable;
        let res = controlled.result;

        let slice_end = res.telemetry.cumulative_sub_ticks;
        let stopped_by_hard_limit = matches!(
            res.outcome.status,
            search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::WorkLimit
            } | search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        ) && (limits.reached(slice_end) || hard_hit_possible);
        let bound = res.outcome.best_dual_bound.as_ref();
        if stopped_by_hard_limit {
            level_events.record_bound_quiet(b_idx, bound);
        } else {
            level_events.record_bound(b_idx, bound, observer, slice_end);
        }

        acc.absorb_slice(&res);
        let tp = res.telemetry.metrics.tree_progress();
        if tp.is_closed() {
            progress.closed_tree = Some(tp);
        } else {
            acc.total_metrics.record_tree_progress(tp);
        }
        progress.nodes = progress.nodes.saturating_add(res.outcome.nodes_explored);
        progress.work = progress
            .work
            .saturating_add(res.outcome.work_spent_sub_ticks);
        progress.record_bounds(b_idx, block, &res.outcome);

        adopt_carryover(block, res.carryover, res.incumbent);
        if ctx.single_unmapped_parent && res.optimality.is_some() {
            acc.final_opt = res.optimality;
        }
        acc.absorb_cert(
            #[cfg(feature = "vipr")]
            ctx.lvl_id,
            res.cert,
        );

        Ok(self.settle(
            res.outcome.status,
            res.ray,
            hard_hit_possible,
            block,
            progress,
            acc,
        ))
    }

    /// Acts on the slice's `status`, breaking when the level must stop.
    fn settle(
        &self,
        status: search::SolveStatus,
        ray: Option<proof::Ray>,
        hard_hit_possible: bool,
        block: &mut super::ActiveBlock,
        progress: &mut LevelProgress,
        acc: &mut LevelAccumulators,
    ) -> ControlFlow<()> {
        match status {
            search::SolveStatus::Optimal => {
                block.settled_optimal = true;
            }
            search::SolveStatus::Infeasible => {
                progress.any_infeasible = true;
                return ControlFlow::Break(());
            }
            search::SolveStatus::Unbounded => {
                progress.any_unbounded = true;
                if let Some(slot) = progress.unbounded.get_mut(self.b_idx) {
                    *slot = true;
                }
                if acc.final_ray.is_none() || progress.any_inf_or_unb {
                    acc.final_ray = reassemble::parent_ray(ray, block.orig_col_map.as_ref());
                }
            }
            search::SolveStatus::InfeasibleOrUnbounded => {
                progress.any_inf_or_unb = true;
                if let Some(slot) = progress.inf_or_unb.get_mut(self.b_idx) {
                    *slot = true;
                }
                if acc.final_ray.is_none() {
                    acc.final_ray = reassemble::parent_ray(ray, block.orig_col_map.as_ref());
                }
            }
            search::SolveStatus::FeasibleStopped { reason }
            | search::SolveStatus::UnsettledStopped { reason } => {
                let hard_reached = self.limits.reached(acc.cumulative_sub_ticks);
                let continue_next_slice = matches!(reason, clock::StopReason::WorkLimit)
                    && !hard_reached
                    && match self.pass {
                        BlockPass::RootInit => true,
                        BlockPass::TreeQuantum(Some(_)) => !hard_hit_possible,
                        BlockPass::TreeQuantum(None) => false,
                    };
                if !continue_next_slice {
                    progress.stop_reason = Some(reason);
                    return ControlFlow::Break(());
                }
            }
        }

        ControlFlow::Continue(())
    }
}

/// Builds the solve request of `block`'s next slice on level `lvl_id`.
fn slice_input(
    lvl_id: problem::objective::LevelId,
    block: &super::ActiveBlock,
    acc: &LevelAccumulators,
) -> Result<coordinator::SingleLevelInput, search::SearchError> {
    let held_limits: Vec<space::hold::Hold> = block
        .local_exact_holds
        .iter()
        .map(|&(id, ref lim)| {
            holds::rational_to_core_value(lim).map(|val| space::hold::Hold::new(id, val))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let exact_held: Vec<number::Rational> = block
        .local_exact_holds
        .iter()
        .map(|(_, lim)| lim.clone())
        .collect();

    Ok(coordinator::SingleLevelInput {
        projected_basis: None,
        clone_state: block.working.clone(),
        active_level: lvl_id,
        held_limits,
        exact_held,
        warm_start_points: block.warm_starts.clone(),
        historical_sub_ticks: acc.cumulative_sub_ticks,
        historical_stats: acc.cumulative_stats,
        ablation: acc.total_heur.ablation_overrides().clone(),
    })
}

/// Moves what a slice leaves behind into `block` for its next slice or level.
fn adopt_carryover(
    block: &mut super::ActiveBlock,
    carryover: coordinator::records::LevelCarryover,
    incumbent: Option<search::IncumbentRecord>,
) {
    block.working.carried_basis = carryover.final_basis;
    block.working.carried_cuts = carryover.surviving_cuts;
    block.working.cuts_in_working_space = false;
    block.working.carried_below = carryover.carried_below;
    block.working.carried_clauses = carryover.surviving_clauses;
    block.working.carried_fixings = carryover.surviving_fixings;
    block.working.carried_pseudocosts = carryover.surviving_pseudocosts;
    block.cached_reduced = carryover.cached_reduced;
    if incumbent.is_some() {
        block.working.carried_incumbent = incumbent;
    }
    if carryover.root_postsolve.is_some() {
        block.last_postsolve = carryover.root_postsolve;
    }
    if carryover.root_reduced_costs.is_some() {
        block.last_reduced_costs = carryover.root_reduced_costs;
    }
}

fn slice_policy_for_pass(
    pass: BlockPass,
    block: &super::ActiveBlock,
    level_policy: &policy::MipPolicy,
    cumulative_sub_ticks: u64,
    limits: LimitState,
) -> (coordinator::SolvePhaseMode, policy::MipPolicy, bool) {
    match pass {
        BlockPass::RootInit => {
            let mut p = *level_policy;
            p.execution.work_limit = limits.exec_cap.map(policy::DetBudget::from_sub_ticks);
            p.search.budgets.level_work_limit = limits.level_left(cumulative_sub_ticks);
            (
                coordinator::SolvePhaseMode::RootInit,
                p,
                limits.hard_cap().is_some(),
            )
        }
        BlockPass::TreeQuantum(Some(q_ticks)) => {
            let block_nnz = decompose::problem_nnz(&block.working.current_problem);
            let base_quantum_sub = policy::DetBudget::from_ticks(q_ticks).sub_ticks();
            let quantum_sub = base_quantum_sub.max(clock::DetClock::work_units_to_sub_ticks(
                block_nnz.saturating_mul(q_ticks),
            ));
            let target_sub = cumulative_sub_ticks.saturating_add(quantum_sub);
            let hit_possible = limits.hard_cap().is_some_and(|cap| target_sub >= cap);
            let exec_bounded = limits
                .exec_cap
                .map_or(target_sub, |cap| target_sub.min(cap));
            let mut p = *level_policy;
            p.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(exec_bounded));
            p.search.budgets.level_work_limit = limits.level_left(cumulative_sub_ticks);
            (coordinator::SolvePhaseMode::TreeQuantum, p, hit_possible)
        }
        BlockPass::TreeQuantum(None) => {
            let mut p = *level_policy;
            p.execution.work_limit = limits.exec_cap.map(policy::DetBudget::from_sub_ticks);
            p.search.budgets.level_work_limit = limits.level_left(cumulative_sub_ticks);
            (
                coordinator::SolvePhaseMode::Full,
                p,
                limits.hard_cap().is_some(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_model::policy;

    fn limits(exec: [Option<u64>; 2], level: Option<u64>, start: u64) -> super::LimitState {
        let budget = |ticks: Option<u64>| ticks.map(policy::DetBudget::from_sub_ticks);
        let [mut solve, mut level_policy] = [policy::MipPolicy::default(); 2];
        solve.execution.work_limit = budget(exec[0]);
        level_policy.execution.work_limit = budget(exec[1]);
        level_policy.search.budgets.level_work_limit = budget(level);
        super::LimitState::new(&solve, &level_policy, start)
    }

    #[test]
    fn the_nearest_of_the_three_limits_stops_the_level() {
        let far = Some(1 << 50);
        for (exec, level, start, cap) in [
            ([Some(100), far], far, 0, Some(100)),
            ([far, Some(100)], far, 0, Some(100)),
            ([far, far], Some(60), 40, Some(100)),
            ([Some(100), None], None, 0, Some(100)),
            ([None, None], None, 7, None),
        ] {
            let limits = limits(exec, level, start);
            assert_eq!(limits.hard_cap(), cap);
            assert!(!limits.reached(99));
            assert_eq!(limits.reached(100), cap.is_some());
        }
    }

    // A slice is given what the level has left, and never an empty limit.
    #[test]
    fn a_slice_gets_the_rest_of_the_level_limit() {
        let limits = limits([Some(500), None], Some(60), 40);
        let left = |spent| limits.level_left(spent).map(policy::DetBudget::sub_ticks);
        assert_eq!(left(70), Some(30));
        assert_eq!(left(100), Some(1));
    }
}
