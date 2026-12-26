//! Per-worker node batch execution, generation-stamped cut delta sync, clause delta sync,
//! and metered tree heuristics.

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::stitch;
use milp_core::problem::column;
use milp_core::{check, clock, domain, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, suite};
use milp_model::kernel::{conflict, cut, model, trail};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use crate::branch::{self, candidate, eval, reduced_costs, state, store, worker};
use crate::{self as search, commit};

pub(crate) mod candidates;
mod gating;
pub(crate) mod snapshot;

mod batch;
mod cut_sync;
pub(crate) mod execute;
mod live_dive;
mod tree_heur;
mod tree_heur_ctx;

#[cfg(test)]
mod tests;

pub(super) const PARALLEL_SLICE_MULTIPLIER: u64 = 16;

/// Deepest/tightest solved fractional tree-node snapshot captured for downstream tree heuristics.
#[derive(Clone, Debug)]
pub(crate) struct FractionalNodeSnapshot {
    pub(crate) depth: u32,
    pub(crate) primals: Vec<f64>,
    pub(crate) lower_bound: Option<number::Rational>,
    pub(crate) local_boxes: LazyNodeBoxes,
}

/// A node's local column boxes kept as the tightenings that produce them from the model bounds:
/// the worker trail's entries, then the global fixings, then the node deltas. Capturing costs the
/// tightenings; the dense boxes are built only for the heuristic call that uses them.
#[derive(Clone, Debug)]
pub(crate) struct LazyNodeBoxes {
    model: Arc<model::Model>,
    trail_and_deltas: Vec<(column::Id, domain::Side, i64)>,
    deltas_start: usize,
    global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
}

impl LazyNodeBoxes {
    /// Captures `node`'s boxes on `slot`'s current trail.
    fn capture(slot: &mut WorkerSlot, view: &EpochSharedView, node: &store::StoredNode) -> Self {
        Self::from_parts(
            &view.ctx.problems.kernel_model,
            slot.state.relaxation.trail.kernel(),
            &view.bounds.global_fixings,
            &node.payload.deltas,
            &mut slot.state.runtime.clock,
        )
    }

    /// Updates `self` in place with `node`'s boxes on `slot`'s current trail, reusing buffers.
    fn capture_into(
        &mut self,
        slot: &mut WorkerSlot,
        view: &EpochSharedView,
        node: &store::StoredNode,
    ) {
        let model = &view.ctx.problems.kernel_model;
        let kernel_trail = slot.state.relaxation.trail.kernel();
        let global_fixings = &view.bounds.global_fixings;
        let deltas = &node.payload.deltas;
        let entries = kernel_trail.entries();
        self.trail_and_deltas.clear();
        self.trail_and_deltas
            .reserve(entries.len().saturating_add(deltas.len()));
        self.trail_and_deltas
            .extend(entries.iter().map(|e| (e.column, e.side, e.applied)));
        self.deltas_start = self.trail_and_deltas.len();
        self.trail_and_deltas
            .extend(deltas.iter().map(|d| (d.column, d.side, d.value)));
        slot.state
            .runtime
            .clock
            .record_scan(self.trail_and_deltas.len());
        if !Arc::ptr_eq(&self.model, model) {
            self.model = Arc::clone(model);
        }
        if !Arc::ptr_eq(&self.global_fixings, global_fixings) {
            self.global_fixings = Arc::clone(global_fixings);
        }
    }

    /// Captures the boxes of `kernel_trail` under `global_fixings` and `deltas`, one Scan op per
    /// tightening copied.
    fn from_parts(
        model: &Arc<model::Model>,
        kernel_trail: &trail::Trail,
        global_fixings: &Arc<Vec<reduced_costs::GlobalFixing>>,
        deltas: &[branch::trail::PendingBoundDelta],
        clock: &mut clock::DetClock,
    ) -> Self {
        let entries = kernel_trail.entries();
        let mut trail_and_deltas = Vec::with_capacity(entries.len().saturating_add(deltas.len()));
        trail_and_deltas.extend(entries.iter().map(|e| (e.column, e.side, e.applied)));
        let deltas_start = trail_and_deltas.len();
        trail_and_deltas.extend(deltas.iter().map(|d| (d.column, d.side, d.value)));
        clock.record_scan(trail_and_deltas.len());
        Self {
            model: Arc::clone(model),
            trail_and_deltas,
            deltas_start,
            global_fixings: Arc::clone(global_fixings),
        }
    }

    /// Builds the dense boxes, one Scan op per column and per tightening applied.
    pub(crate) fn build(&self, clock: &mut clock::DetClock) -> Vec<trail::ColBox> {
        let mut boxes: Vec<trail::ColBox> = self
            .model
            .columns()
            .iter()
            .copied()
            .map(trail::ColBox::from_spec)
            .collect();
        let (trail_part, delta_part) = self
            .trail_and_deltas
            .split_at(self.deltas_start.min(self.trail_and_deltas.len()));
        let fixings = self
            .global_fixings
            .iter()
            .map(|g| (g.column, g.side, g.value));
        let ops = boxes
            .len()
            .saturating_add(self.trail_and_deltas.len())
            .saturating_add(self.global_fixings.len());
        clock.record_scan(ops);
        let ordered = trail_part
            .iter()
            .copied()
            .chain(fixings)
            .chain(delta_part.iter().copied());
        for (col, side, value) in ordered {
            snapshot::tighten_box(&mut boxes, col, side, value);
        }

        boxes
    }
}

/// Returns [`candidate::CutoffRule::AtMost`] when earlier lexicographic levels follow.
pub(crate) fn cutoff_rule_for_ctx(ctx: &state::LevelContext) -> candidate::CutoffRule {
    if ctx.objective.position == problem::objective::Position::Earlier
        || ctx.objective.active_slot.saturating_add(1)
            < ctx.problems.problem.objectives().levels().count()
    {
        candidate::CutoffRule::AtMost
    } else {
        candidate::CutoffRule::StrictlyLess
    }
}

/// Output produced by one worker task execution within a barrier epoch.
pub(crate) struct WorkerTaskResult {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) epoch_delta: worker::WorkerEpochDelta,
    pub(crate) tree: snapshot::WorkerTreeOutput,
    pub(crate) primal: snapshot::WorkerPrimalOutput,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) leaf_closure_proof: eval::LeafClosureProof,
    pub(crate) clock_delta: clock::ClockDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_fragment: Option<stitch::WorkerProofFragment>,
}

/// Persistent worker-local synchronization cursor and solver state across epochs.
pub(crate) struct WorkerSlot {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) state: worker::WorkerState,
    pub(crate) heur_suite: suite::HeurSuite,
    pub(crate) worker_cuts: Vec<pool::WorkerCutRecord>,
    pub(crate) local_clauses: conflict::ConflictStore,
    pub(crate) local_pool: pool::CutPool,
    pub(crate) cursors: snapshot::WorkerSyncCursors,
    pub(crate) heur_runtime: snapshot::WorkerHeurRuntime,
    /// Shared incumbents already offered to `heur_suite`'s pool.
    offered_incumbents: Arc<Vec<Arc<heur::PrimalCandidate>>>,
    cut_sync_scratch: cut_sync::CutSyncScratch,
    /// Reused buffer of [`tree_heur_ctx::fill_node_local_boxes`].
    node_boxes_scratch: Vec<trail::ColBox>,
}

impl WorkerSlot {
    /// Initializes a worker slot reusing a shared pre-lowered LP model and optional warm root basis.
    pub(crate) fn new_with_lowered(
        worker_id: clock::WorkerId,
        ctx: &state::LevelContext,
        lowered: Arc<direct::LoweredModel>,
        warm_basis: Option<&basis::BasisState>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<Self, search::SearchError> {
        let seed = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(worker_id.get());
        let state = worker::WorkerState::from_context_with_lowered(
            ctx,
            Arc::clone(&lowered),
            *mip_policy,
            worker_id,
            seed,
            epoch_gen,
        )?;
        let mut heur_suite = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
        heur_suite.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
        heur_suite.set_lowered_model(Some(Arc::clone(&lowered)));
        heur_suite.set_warm_basis(warm_basis.cloned());
        let local_clauses = conflict::ConflictStore::from_policy(&mip_policy.kernel);
        let local_pool = pool::CutPool::with_capacity(mip_policy.cuts.pool_capacity.as_usize());

        Ok(Self {
            worker_id,
            lowered,
            state,
            heur_suite,
            worker_cuts: Vec::new(),
            local_clauses,
            local_pool,
            cursors: snapshot::WorkerSyncCursors::default(),
            heur_runtime: snapshot::WorkerHeurRuntime::default(),
            offered_incumbents: Arc::default(),
            cut_sync_scratch: cut_sync::CutSyncScratch::default(),
            node_boxes_scratch: Vec::new(),
        })
    }

    /// Offers `rec` to the heuristic suite's own pool when it crushes onto the reduced model.
    fn offer_to_suite_pool(&mut self, view: &EpochSharedView, rec: &search::IncumbentRecord) {
        if let Some(crushed) = commit::crush_incumbent_for_pool(&view.ctx, rec) {
            let _ = self
                .heur_suite
                .pool
                .insert(&view.ctx.problems.kernel_model, crushed);
        }
    }
}

/// Shared immutable epoch snapshot distributed to workers (`Send + Sync`).
pub(crate) struct EpochSharedView {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) tables: snapshot::EpochSharedTables,
    pub(crate) bounds: snapshot::EpochBoundsSnapshot,
    pub(crate) primals: snapshot::EpochPrimalSnapshots,
    pub(crate) clock_ctx: snapshot::EpochClockContext,
    pub(crate) runtime: snapshot::EpochRuntimeMeta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr: snapshot::EpochViprContext,
}

/// Bundled parameters calling [`incumbent_from_heur_candidate`].
pub(crate) struct HeurEvalInput<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) incumbent_bound: Option<&'a number::Rational>,
    pub(crate) incumbent_rank: Option<&'a space::Rank>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) found_at_node: u64,
    pub(crate) found_work_sub_ticks: u64,
    pub(crate) discovery: search::Discovery,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Evaluates and uncrushes a heuristic [`heur::PrimalCandidate`] strictly on the original problem
/// (and active held limits), returning an original-space [`search::IncumbentRecord`] on success.
pub(crate) fn incumbent_from_heur_candidate(
    input: HeurEvalInput<'_>,
    cand: heur::PrimalCandidate,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let orig_rats = input
        .ctx
        .problems
        .postsolve
        .uncrush_rational(&cand.values)
        .ok()?;
    let eval_req = candidate::EvalRequest {
        ctx: input.ctx,
        lp_policy: &input.mip_policy.lp_bridge,
        incumbent_bound: input.incumbent_bound,
        incumbent_rank: input.incumbent_rank,
        incumbent_exact_rank: None,
        held_limits: input.held_limits,
        cutoff_rule: cutoff_rule_for_ctx(input.ctx),
        source: space::lazy::Source::Heuristic,
    };
    let res = candidate::CandidateEvaluator::evaluate(
        eval_req,
        candidate::CandidatePoint::OriginalRational(orig_rats),
        input.cancel,
        clk,
    );
    let inc_state = res.incumbent?;

    incumbent_from_eval_candidate(
        input.ctx,
        &inc_state.candidate,
        cand.source,
        cand.rule,
        input.found_at_node,
        input.found_work_sub_ticks,
        input.discovery.refined_for_rule(cand.rule),
    )
}

/// Converts a verified [`state::IncumbentCandidate`] cleanly into a full original-space
/// [`search::IncumbentRecord`] with original-problem objective coordinates.
pub(crate) fn incumbent_from_eval_candidate(
    ctx: &state::LevelContext,
    cand: &state::IncumbentCandidate,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    found_at_node: u64,
    found_work_sub_ticks: u64,
    discovery: search::Discovery,
) -> Option<search::IncumbentRecord> {
    let orig_vals = cand.original_rational_values.clone();
    let lvl_objs = check::check_problem(
        &ctx.problems.original_problem,
        &orig_vals,
        check::CheckMode::Integral,
    )
    .ok()?;
    let active_obj = lvl_objs
        .get(ctx.objective.active_slot)
        .cloned()
        .unwrap_or_else(|| cand.active_value.clone());

    Some(search::IncumbentRecord::new(
        heur::PrimalCandidate {
            values: orig_vals,
            objective: active_obj,
            source,
            rule,
        },
        found_at_node,
        found_work_sub_ticks,
        lvl_objs,
        cand.source,
        discovery,
    ))
}
