//! Node batches: the consecutive node steps one worker runs in an epoch, with the tree heuristics
//! and live dives they trigger.

use std::ops::ControlFlow;

use milp_core::{clock, space};
use milp_cuts::control;
use milp_cuts::control::tree_policy;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{cert_policy, metrics};
use milp_model::policy;

#[cfg(feature = "vipr")]
use super::cut_sync;
use super::execute::AssignmentOutput;
use super::{gating, live_dive, snapshot, tree_heur, tree_heur_ctx};
use crate::branch::{self, eval, state, store, worker};
use crate::{self as search, epoch};

/// Fixed inputs of one worker's node batch.
struct NodeBatch<'a> {
    view: &'a super::EpochSharedView,
    assignment: &'a epoch::WorkerEpochAssignment,
    cancel: Option<&'a clock::CancelToken>,
    cert_pol: cert_policy::CertificationPolicy,
    /// Whether the batch goes on past its first node.
    use_batch: bool,
    start_sub_ticks: u64,
}

/// Where a node batch stands between two of its nodes.
struct BatchProgress {
    local_queue: Vec<store::StoredNode>,
    first_node: bool,
    tree_heur_ran: bool,
    live_sched: Option<scheduler::HeurScheduler>,
    prev_node_id: Option<space::node::NodeId>,
}

/// What a finished node step means for the rest of the batch.
#[derive(Default)]
struct StepStatus {
    branched: bool,
    paused: bool,
    found_candidate: bool,
}

/// Runs the batch that starts at `root_node`, leaving its open nodes in `out`.
pub(super) fn run_node_batch(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
    root_node: store::StoredNode,
    out: &mut AssignmentOutput,
    cancel: Option<&clock::CancelToken>,
) -> Result<(), search::SearchError> {
    let cert_pol = cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert);
    let batch = NodeBatch {
        view,
        assignment,
        cancel,
        cert_pol,
        use_batch: matches!(view.runtime.topology, worker::ExecutionTopology::Parallel)
            && assignment.kind == search::EpochTaskKind::NodeBatch
            && !cert_pol.emit_vipr_certificate,
        start_sub_ticks: slot.state.runtime.clock.spent_sub_ticks(),
    };
    let mut progress = BatchProgress {
        local_queue: vec![root_node],
        first_node: true,
        tree_heur_ran: false,
        live_sched: None,
        prev_node_id: None,
    };
    let mut prev_len = progress.local_queue.len();
    loop {
        let plunging = progress.local_queue.len() > prev_len;
        let Some(node) = take_next_local_node(&mut progress.local_queue, plunging) else {
            break;
        };
        prev_len = progress.local_queue.len();
        if batch.run_node(slot, node, &mut progress, out)?.is_break() {
            break;
        }
    }
    if slot.local_clauses.has_local_clauses() {
        let paused = out.tree.paused_task.as_ref().map(|paused| &paused.node);
        retain_open_lineages(slot, view, &progress.local_queue, paused);
    }
    out.tree
        .spawned
        .extend(progress.local_queue.into_iter().rev());

    Ok(())
}

/// Drops worker-local clauses valid on no lineage of `queued` or `extra`.
fn retain_open_lineages(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    queued: &[store::StoredNode],
    extra: Option<&store::StoredNode>,
) {
    let lineages: Vec<&space::node::Lineage> = queued
        .iter()
        .chain(extra)
        .map(|node| &node.tree.lineage)
        .collect();
    slot.local_clauses
        .retain_for_open_lineages(view.ctx.objective.active_level, &lineages);
}

impl NodeBatch<'_> {
    /// Solves `node` and runs the heuristics it triggers, breaking when the batch must end.
    fn run_node(
        &self,
        slot: &mut super::WorkerSlot,
        mut node: store::StoredNode,
        progress: &mut BatchProgress,
        out: &mut AssignmentOutput,
    ) -> Result<ControlFlow<()>, search::SearchError> {
        let view = self.view;
        if slot.local_clauses.has_local_clauses()
            && (progress.prev_node_id.is_none() || node.tree.parent != progress.prev_node_id)
        {
            retain_open_lineages(slot, view, &progress.local_queue, Some(&node));
        }
        progress.prev_node_id = Some(node.id);
        let tree_cuts_enabled = self.sync_tree_cuts(slot, &node, progress.first_node);
        let stop_sub_ticks = self.remaining_sub_ticks(&slot.state.runtime.clock);
        if stop_sub_ticks == Some(0) {
            self.put_back(node, progress, out);
            return Ok(ControlFlow::Break(()));
        }
        let spec = worker::NodeRunSpec {
            ctx: &view.ctx,
            global_fixings: view.bounds.global_fixings.as_slice(),
            incumbent_bound: view.bounds.incumbent_bound.as_ref(),
            incumbent_rank: view.bounds.incumbent_rank.as_ref(),
            held_limits: view.bounds.held_limits.as_slice(),
            topology: view.runtime.topology,
            tree_cuts_enabled,
            metrics: Some(&view.clock_ctx.metrics),
            stop_sub_ticks,
        };
        let step = match self.solve_node(slot, &spec, &mut node, out) {
            Ok(step) => step,
            Err(branch::BranchError::Stopped { .. }) => {
                self.put_back(node, progress, out);
                return Ok(ControlFlow::Break(()));
            }
            Err(err) => return Err(err.into()),
        };
        let mut status = self.absorb_step(slot, &node, step, progress, out);
        progress.first_node = false;
        raise_last_dual_bound(slot, &node);
        if status.branched {
            self.capture_frac_snapshot(slot, &node, out);
            status.found_candidate |=
                self.run_node_heuristics(slot, &spec, &node, progress, out)?;
        }

        #[cfg(feature = "vipr")]
        if let Some(ref mut frag) = out.vipr_fragment
            && out.tree.paused_task.is_none()
        {
            cut_sync::record_node_step_vipr(
                frag,
                &view.ctx,
                &view.mip_policy,
                view.vipr.leaf_model.as_deref(),
                &node,
                &progress.local_queue,
                &mut slot.state.runtime.clock,
            )?;
        }

        Ok(if self.is_finished(&status, &slot.state.runtime.clock) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        })
    }

    /// Epoch work left to the batch on `clock`, `None` when unlimited.
    fn remaining_sub_ticks(&self, clock: &clock::DetClock) -> Option<u64> {
        let spent = clock.spent_sub_ticks().saturating_sub(self.start_sub_ticks);
        self.view
            .clock_ctx
            .remaining_work_sub_ticks
            .map(|remaining| remaining.saturating_sub(spent))
    }

    /// Whether the batch ends after a step that ended in `status`.
    fn is_finished(&self, status: &StepStatus, clock: &clock::DetClock) -> bool {
        let batch_work_cap = if self.use_batch {
            let mult = if self.view.bounds.incumbent_bound.is_some() {
                super::PARALLEL_SLICE_MULTIPLIER
            } else {
                super::PARALLEL_SLICE_MULTIPLIER / 4
            };
            self.assignment.work_cap_sub_ticks.saturating_mul(mult)
        } else {
            self.assignment.work_cap_sub_ticks
        };

        !self.use_batch
            || status.found_candidate
            || status.paused
            || clock.spent_sub_ticks().saturating_sub(self.start_sub_ticks) >= batch_work_cap
            || self.remaining_sub_ticks(clock) == Some(0)
            || clock::CancelToken::any_cancelled(self.cancel)
    }

    /// Returns a node the work limit left unsolved: paused when it is the batch's first, else
    /// queued.
    fn put_back(
        &self,
        node: store::StoredNode,
        progress: &mut BatchProgress,
        out: &mut AssignmentOutput,
    ) {
        if progress.first_node {
            out.tree.paused_task = Some(epoch::PausedNodeRecord::from_node(
                self.assignment.worker_id,
                node,
                store::PausedTaskKind::NodeLp,
            ));
        } else {
            progress.local_queue.push(node);
        }
    }

    /// Decides whether `node` separates cuts and, if so, brings the local pool up to date.
    fn sync_tree_cuts(
        &self,
        slot: &mut super::WorkerSlot,
        node: &store::StoredNode,
        first_node: bool,
    ) -> policy::Switch {
        let view = self.view;
        let cuts_on_node = view.mip_policy.cuts.enabled.is_on()
            && view.mip_policy.cuts.node_rounds.get() > 0
            && !self.cert_pol.require_certified_cuts
            && if first_node {
                self.assignment.apply_tree_cuts
            } else {
                self.is_cut_eligible(slot, node)
            };
        if !cuts_on_node {
            return policy::Switch::Off;
        }
        if slot.cursors.local_pool_rev != view.tables.pool.rev
            && let Some(ref shared_pool) = view.tables.pool.table
        {
            slot.local_pool.sync_from(shared_pool);
            slot.cursors.local_pool_rev = view.tables.pool.rev;
        }

        policy::Switch::On
    }

    /// Cut eligibility of a node after the first, under the work spent up to now in the batch.
    fn is_cut_eligible(&self, slot: &super::WorkerSlot, node: &store::StoredNode) -> bool {
        let view = self.view;
        let mut combined = view.clock_ctx.metrics.clone();
        combined.merge_delta(&slot.state.pending.metrics);

        epoch::tree_cuts_budget_allows_with_regime(
            &combined,
            &view.mip_policy.cuts,
            Some(&view.runtime.search_regime),
        ) && control::CutLoopController::is_node_eligible(
            &tree_policy::TreeCutEligibilityInput::new(view.mip_policy.cuts, node.tree.depth, 0)
                .with_bounds(
                    node.bound.lower.as_ref(),
                    view.bounds.best_dual_bound.as_ref(),
                    view.bounds.incumbent_bound.as_ref(),
                )
                .with_domination_mode(tree_policy::IncumbentDominationMode::StrictOnly)
                .with_work(
                    combined.phase_sub_ticks(metrics::Phase::NodeLp),
                    combined.phase_sub_ticks(metrics::Phase::TreeCuts),
                )
                .with_regime(Some(view.runtime.search_regime)),
            slot.state.tree_family_tracker(),
        )
        .is_eligible()
    }

    /// Runs the node step, keeping its cuts and primals in `out` and passing its LP cost on to the
    /// heuristic suite.
    fn solve_node(
        &self,
        slot: &mut super::WorkerSlot,
        spec: &worker::NodeRunSpec<'_>,
        node: &mut store::StoredNode,
        out: &mut AssignmentOutput,
    ) -> Result<worker::NodeStepKind, branch::BranchError> {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut slot.local_clauses),
            cut_pool: spec
                .tree_cuts_enabled
                .is_on()
                .then_some(&mut slot.local_pool),
            cancel: self.cancel,
        };
        let node_lp_before = slot.state.pending.metrics.node_lp_sub_ticks;
        let step = worker::run_node_step(spec, node, &mut slot.state, &mut tables)?;
        let node_lp_cost = slot
            .state
            .pending
            .metrics
            .node_lp_sub_ticks
            .saturating_sub(node_lp_before);
        if node_lp_cost > 0 {
            slot.heur_suite.set_lp_cost_hint_sub_ticks(node_lp_cost);
        }
        out.separated_cuts.extend(step.emitted_cuts);
        if step.last_primals.is_some() {
            out.primal.last_primals = step.last_primals;
        }

        Ok(step.kind)
    }

    /// Moves the step's children and incumbent into the batch.
    fn absorb_step(
        &self,
        slot: &mut super::WorkerSlot,
        node: &store::StoredNode,
        step: worker::NodeStepKind,
        progress: &mut BatchProgress,
        out: &mut AssignmentOutput,
    ) -> StepStatus {
        let mut status = StepStatus::default();
        match step {
            worker::NodeStepKind::IntegralAccepted {
                incumbent,
                children,
                closure_proof,
            } => {
                if children.is_empty() {
                    close_integral_leaf(node, closure_proof, progress, out);
                }
                if let Some(rec) = self.accept_integral(slot, &incumbent.candidate) {
                    out.push_found([rec], &slot.state.runtime.clock);
                    status.found_candidate = true;
                }
                push_children(node, children, progress, out);
            }
            // The re-solve stands in for the same node: nothing closes.
            worker::NodeStepKind::LazyReenqueue { child } => {
                progress.local_queue.push(child);
            }
            worker::NodeStepKind::Branched { children, .. } => {
                status.branched = true;
                push_children(node, children, progress, out);
            }
            worker::NodeStepKind::Paused { task, updated_node } => {
                status.paused = true;
                if progress.first_node {
                    out.tree.paused_task = Some(epoch::PausedNodeRecord {
                        task,
                        node: updated_node,
                    });
                } else {
                    progress.local_queue.push(updated_node);
                }
            }
            worker::NodeStepKind::IntegralRejected { closure_proof } => {
                close_integral_leaf(node, closure_proof, progress, out);
                out.tree.tree_delta.record_step(node.tree.depth, []);
            }
            worker::NodeStepKind::DomainCrossed
            | worker::NodeStepKind::Narrowed
            | worker::NodeStepKind::ClosedInfeasible
            | worker::NodeStepKind::ClosedCutoff
            | worker::NodeStepKind::ClosedDominated => {
                epoch::mark_direct_sibling_explored(node, &mut progress.local_queue);
                out.tree.tree_delta.record_step(node.tree.depth, []);
            }
        }

        status
    }

    /// Records an integral relaxation point as an incumbent and offers it to the worker's pool.
    fn accept_integral(
        &self,
        slot: &mut super::WorkerSlot,
        candidate: &state::IncumbentCandidate,
    ) -> Option<search::IncumbentRecord> {
        let view = self.view;
        let rec = super::incumbent_from_eval_candidate(
            &view.ctx,
            candidate,
            heur::CandidateSource::Rounding,
            None,
            view.bounds.nodes_explored,
            view.clock_ctx.level_sub_ticks_at_epoch_start,
            search::Discovery::new(
                heur::ExecutionStage::Tree,
                metrics::Phase::NodeLp,
                view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
            ),
        )?;
        slot.offer_to_suite_pool(view, &rec);

        Some(rec)
    }

    /// Keeps the branched node's relaxation when it is the best fractional one of the epoch.
    fn capture_frac_snapshot(
        &self,
        slot: &mut super::WorkerSlot,
        node: &store::StoredNode,
        out: &mut AssignmentOutput,
    ) {
        let primal = &mut out.primal;
        let Some(ref primals) = primal.last_primals else {
            return;
        };
        if !snapshot::is_better_frac_snapshot_key(
            node.tree.depth,
            node.bound.lower.as_ref(),
            primal.frac_snapshot.as_ref(),
        ) {
            return;
        }
        match primal.frac_snapshot {
            Some(ref mut fs) => {
                fs.depth = node.tree.depth;
                fs.primals.clear();
                fs.primals.extend_from_slice(primals);
                fs.lower_bound.clone_from(&node.bound.lower);
                fs.local_boxes.capture_into(slot, self.view, node);
            }
            None => {
                primal.frac_snapshot = Some(super::FractionalNodeSnapshot {
                    depth: node.tree.depth,
                    primals: primals.clone(),
                    lower_bound: node.bound.lower.clone(),
                    local_boxes: super::LazyNodeBoxes::capture(slot, self.view, node),
                });
            }
        }
    }

    /// Runs the assigned tree rule on the batch's first branched node, then a live dive unless
    /// that rule was a dive or found a candidate. Returns whether either found one.
    fn run_node_heuristics(
        &self,
        slot: &mut super::WorkerSlot,
        spec: &worker::NodeRunSpec<'_>,
        node: &store::StoredNode,
        progress: &mut BatchProgress,
        out: &mut AssignmentOutput,
    ) -> Result<bool, search::SearchError> {
        let view = self.view;
        let mut ran_dive = false;
        if !progress.tree_heur_ran {
            progress.tree_heur_ran = true;
            ran_dive = self
                .assignment
                .tree_heur
                .is_some_and(|r| matches!(r, heur::RuleFamily::Dive(_)));
            if self.run_assigned_rule(slot, node, out)? {
                return Ok(true);
            }
        }
        if ran_dive || view.mip_policy.heur.enabled.is_off() || self.cert_pol.emit_vipr_certificate
        {
            return Ok(false);
        }
        let Some(ref node_primals) = out.primal.last_primals else {
            return Ok(false);
        };
        let stop_cap = self.remaining_sub_ticks(&slot.state.runtime.clock);
        let live_sched = progress
            .live_sched
            .get_or_insert_with(|| live_dive::build_worker_live_scheduler(slot, view));
        let live_out = live_dive::maybe_run_live_node_dive(
            slot,
            view,
            spec,
            (node, node_primals),
            live_sched,
            stop_cap,
            self.cancel,
        )?;

        Ok(out.absorb_heuristic(live_out, &slot.state.runtime.clock))
    }

    /// Runs the assignment's tree rule from `node`, returning whether it found a candidate.
    fn run_assigned_rule(
        &self,
        slot: &mut super::WorkerSlot,
        node: &store::StoredNode,
        out: &mut AssignmentOutput,
    ) -> Result<bool, search::SearchError> {
        let live_lp = if self.assignment.kind == search::EpochTaskKind::NodeBatch {
            tree_heur_ctx::LiveLpAccess::ReuseWorkerLp
        } else {
            tree_heur_ctx::LiveLpAccess::Detached
        };
        let stop_sub_ticks = self.remaining_sub_ticks(&slot.state.runtime.clock);
        let needs_boxes = gating::assignment_needs_local_boxes(self.view, self.assignment);
        let mut boxes = std::mem::take(&mut slot.node_boxes_scratch);
        if needs_boxes {
            tree_heur_ctx::fill_node_local_boxes(slot, self.view, node, &mut boxes);
        }
        let heur_out = tree_heur::dispatch_worker_tree_heur(
            slot,
            self.view,
            self.assignment,
            tree_heur_ctx::TreeNodeHeurContext {
                node_primals: out.primal.last_primals.as_deref(),
                node_lower_bound: node.bound.lower.as_ref(),
                local_boxes: needs_boxes.then_some(boxes.as_slice()),
                live_lp,
                stop_sub_ticks,
            },
            self.cancel,
        )?;
        slot.node_boxes_scratch = boxes;

        Ok(out.absorb_heuristic(heur_out, &slot.state.runtime.clock))
    }
}

/// Notes the closure proof of an integral leaf, on its open sibling too when it is proven.
fn close_integral_leaf(
    node: &store::StoredNode,
    closure_proof: eval::LeafClosureProof,
    progress: &mut BatchProgress,
    out: &mut AssignmentOutput,
) {
    out.leaf_closure_proof = out.leaf_closure_proof.combine(closure_proof);
    epoch::mark_proven_leaf_sibling_explored(node, closure_proof, &mut progress.local_queue);
}

/// Pops the most recently queued node while plunging; otherwise removes the queued node with the
/// smallest exact lower bound, breaking ties by greater depth and then canonical node id.
fn take_next_local_node(
    queue: &mut Vec<store::StoredNode>,
    plunging: bool,
) -> Option<store::StoredNode> {
    if plunging || queue.len() <= 1 {
        return queue.pop();
    }
    let best = queue
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.bound
                .lower
                .cmp(&b.bound.lower)
                .then_with(|| b.tree.depth.cmp(&a.tree.depth))
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|(i, _)| i)?;

    Some(queue.remove(best))
}

/// Queues `children` so the first is popped next.
fn push_children(
    node: &store::StoredNode,
    children: Vec<store::StoredNode>,
    progress: &mut BatchProgress,
    out: &mut AssignmentOutput,
) {
    out.tree
        .tree_delta
        .record_step(node.tree.depth, children.iter().map(|c| c.tree.depth));
    progress.local_queue.extend(children.into_iter().rev());
}

/// Raises the worker's last known dual bound to that of `node`.
fn raise_last_dual_bound(slot: &mut super::WorkerSlot, node: &store::StoredNode) {
    if let Some(ref lb) = node.bound.lower {
        let lb_f = lb.to_f64_lossy();
        if lb_f.is_finite() {
            slot.heur_runtime.last_dual_bound_f64 = Some(
                slot.heur_runtime
                    .last_dual_bound_f64
                    .map_or(lb_f, |prev| prev.max(lb_f)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::space;
    use milp_exact::number;

    use super::{store, take_next_local_node};

    fn node_id(seq: u64) -> space::node::NodeId {
        space::node::NodeId::new(0, seq)
    }

    fn queued_node(
        seq: u64,
        depth: u32,
        lower: Option<(i128, i128)>,
    ) -> Result<store::StoredNode, number::NumericError> {
        let mut node = store::StoredNode::root(node_id(seq), 0);
        node.tree.depth = depth;
        node.bound.lower = lower
            .map(|(num, den)| number::Rational::new(num, den))
            .transpose()?;

        Ok(node)
    }

    fn queue_ids(queue: &[store::StoredNode]) -> Vec<space::node::NodeId> {
        queue.iter().map(|node| node.id).collect()
    }

    #[test]
    fn take_next_local_node_empty_and_singleton() -> Result<(), number::NumericError> {
        let mut empty = Vec::new();
        assert_eq!(take_next_local_node(&mut empty, true), None);
        assert_eq!(take_next_local_node(&mut empty, false), None);

        for plunging in [true, false] {
            let mut single = vec![queued_node(7, 2, Some((3, 2)))?];
            let taken = take_next_local_node(&mut single, plunging);
            assert_eq!(taken.map(|node| node.id), Some(node_id(7)));
            assert!(single.is_empty());
        }

        Ok(())
    }

    #[test]
    fn take_next_local_node_plunging_pops_lifo() -> Result<(), number::NumericError> {
        let mut queue = vec![
            queued_node(1, 3, Some((-5, 1)))?,
            queued_node(2, 1, None)?,
            queued_node(3, 0, Some((10, 1)))?,
        ];

        let taken = take_next_local_node(&mut queue, true);
        assert_eq!(taken.map(|node| node.id), Some(node_id(3)));
        assert_eq!(queue_ids(&queue), vec![node_id(1), node_id(2)]);

        Ok(())
    }

    #[test]
    fn take_next_local_node_orders_bound_depth_id_and_preserves_rest()
    -> Result<(), number::NumericError> {
        let tight = (1_i128, 1_000_000_000_000_000_001_i128);
        let slightly_higher = (1_i128, 1_000_000_000_000_000_000_i128);
        let mut queue = vec![
            queued_node(10, 4, Some(slightly_higher))?,
            queued_node(1, 1, Some(tight))?,
            queued_node(5, 3, Some(tight))?,
            queued_node(9, 2, None)?,
            queued_node(3, 3, Some(tight))?,
            queued_node(8, 2, Some(slightly_higher))?,
        ];

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(9))
        );
        assert_eq!(
            queue_ids(&queue),
            vec![node_id(10), node_id(1), node_id(5), node_id(3), node_id(8)]
        );

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(3))
        );
        assert_eq!(
            queue_ids(&queue),
            vec![node_id(10), node_id(1), node_id(5), node_id(8)]
        );

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(5))
        );
        assert_eq!(queue_ids(&queue), vec![node_id(10), node_id(1), node_id(8)]);

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(1))
        );
        assert_eq!(queue_ids(&queue), vec![node_id(10), node_id(8)]);

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(10))
        );
        assert_eq!(queue_ids(&queue), vec![node_id(8)]);

        assert_eq!(
            take_next_local_node(&mut queue, false).map(|n| n.id),
            Some(node_id(8))
        );
        assert!(queue.is_empty());

        Ok(())
    }
}
