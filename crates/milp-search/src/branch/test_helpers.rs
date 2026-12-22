//! Test-only convenience wrappers for branching unit tests.

use std::sync::Arc;

use milp_core::clock;
use milp_core::problem;
use milp_cuts::control as scheduler;
use milp_cuts::pool;
use milp_model::kernel::{metrics, model};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use super::{eval, state, trail, tree_cuts, worker};

/// Initializes a root [`trail::BranchTrail`] directly from a [`problem::Problem`].
pub(crate) fn trail_from_problem(
    prob: &problem::Problem,
) -> Result<trail::BranchTrail, model::ModelError> {
    let km = model::Model::from_problem(prob)?;

    Ok(trail::BranchTrail::from_model(&km))
}

/// Initializes a [`worker::WorkerState`] by lowering `ctx`'s kernel model on demand.
pub(super) fn worker_from_context(
    ctx: &state::LevelContext,
    mip: policy::MipPolicy,
    worker_id: clock::WorkerId,
    seed: u64,
    epoch: u32,
) -> Result<worker::WorkerState, super::BranchError> {
    let lowered = Arc::new(
        direct::lower_kernel_model(&ctx.problems.kernel_model).map_err(|err| {
            super::BranchError::Session(session::SessionError::Direct { error: err })
        })?,
    );

    worker::WorkerState::from_context_with_lowered(ctx, lowered, mip, worker_id, seed, epoch)
}

/// Solves a relaxation with tree cuts and discards the optional returned basis snapshot.
pub(super) fn solve_relaxation_with_tree_cuts(
    req: eval::RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: eval::RelaxSolveTargets<'_>,
    tree_cuts: &mut tree_cuts::TreeCutController,
    cut_scheduler: &mut scheduler::CutSchedulerState,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, super::BranchError> {
    let mut scratch = tree_cuts::round::NodeCutScratch::default();
    let (outcome, _) = eval::solve_relaxation_with_tree_cuts_and_basis(
        req,
        trail,
        lp,
        targets,
        (tree_cuts, cut_scheduler, &mut scratch),
        clock,
    )?;

    Ok(outcome)
}

/// Executes one tree-node separation and lazy-cut pass using a fresh default controller.
pub(super) fn run_node_cut_round(
    req: tree_cuts::NodeCutRoundRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    metrics_delta: &mut metrics::MetricsDelta,
    clock: &mut clock::DetClock,
) -> Result<tree_cuts::NodeCutRoundResult, super::BranchError> {
    let prob = &req.ctx.problems.problem;
    let initial_rows = prob.constraints().linear_count().max(1);
    let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
    let mut controller = scheduler::CutLoopController::new(
        req.cuts_policy,
        scheduler::ContextMode::TreeNode {
            depth: req.node.tree.depth,
        },
        initial_rows,
        prob.columns().len().max(1),
        tree_cuts::MIN_TREE_CUT_WORK_SUB_TICKS,
        None,
    )
    .with_lp_baseline(initial_rows, initial_nnz);
    if cut_pool.total_accepted() > 0 {
        controller.seed_from_pool_history(cut_pool.accepted_by_slot());
    }
    let budget = controller.next_round_budget();
    let mut scratch = tree_cuts::round::NodeCutScratch::default();
    let mut runtime = tree_cuts::round::NodeCutRoundRuntime {
        cut_pool,
        controller: &mut controller,
        budget,
        metrics_delta,
        clock,
        rc_raw_cutoff: None,
        ablation: None,
        scratch: &mut scratch,
    };
    let (res, _, _) =
        tree_cuts::round::run_node_cut_round_with_controller(req, trail, lp, &mut runtime)?;

    Ok(res)
}
