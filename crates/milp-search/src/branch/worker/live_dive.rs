//! Credit-gated warm-basis live-node diving request, result, and step execution.

use milp_core::problem::column;
use milp_core::{clock, domain, invariant, util};
use milp_model::kernel::{dive, model, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::bound;

use super::live_dive_ops;
use super::path_cache;
use super::step;
use super::sync;
use crate::branch::{self, explain, state, store, trail};

/// Inputs configuring a credit-gated live-node warm-basis dive on [`super::WorkerState`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct LiveNodeDiveRequest<'a> {
    /// Active node execution context and exact bounds/holds.
    pub spec: &'a step::NodeRunSpec<'a>,
    /// Fractional node just branched upon.
    pub node: &'a store::StoredNode,
    /// Optimal LP relaxation vector solved at `node`.
    pub initial_primals: &'a [f64],
    /// Optional root LP primal vector orienting [`dive::DiveArm::Linesearch`] before incumbent discovery.
    pub root_point: Option<&'a [f64]>,
    /// Optional best-known incumbent coordinate vector in kernel column order.
    pub incumbent_f64: Option<&'a [f64]>,
    /// Selected diving arm guiding fixing order and direction.
    pub arm: dive::DiveArm,
    /// Deterministic `DetClock` sub-tick budget granted by the heuristic scheduler.
    pub budget_sub_ticks: u64,
    /// Optional remaining global work budget stop cap (`DetClock::push_bounded_frame_sub_ticks`).
    pub stop_sub_ticks: Option<u64>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a clock::CancelToken>,
}

/// Outcome returned by [`super::WorkerState::run_live_node_dive`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LiveNodeDiveResult {
    /// Verified incumbent candidate discovered by the live-node dive, if any.
    pub candidate: Option<state::IncumbentState>,
    /// Honest deterministic sub-ticks spent by the dive (including rollback/restore).
    pub spent_sub_ticks: u64,
    /// Sub-ticks attributed to simplex LP solves/updates during the dive.
    pub lp_sub_ticks: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LiveDiveChoice {
    pub(super) score: f64,
    pub(super) col: usize,
    pub(super) primary_side: domain::Side,
    pub(super) primary_val: i64,
    pub(super) alt_side: domain::Side,
    pub(super) alt_val: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NodeReplayMode {
    InPlaceTip,
    ReplayFromRoot,
}

pub(super) struct LiveDiveChoiceContext<'a> {
    pub(super) spec: &'a step::NodeRunSpec<'a>,
    pub(super) branch_trail: &'a trail::BranchTrail,
    pub(super) primal: &'a [f64],
    pub(super) obj_coeffs: &'a [f64],
    pub(super) root_point: Option<&'a [f64]>,
    pub(super) incumbent_f64: Option<&'a [f64]>,
    pub(super) pc_table: &'a branch::PseudocostTable,
    pub(super) arm: dive::DiveArm,
}

impl super::WorkerState {
    /// Executes a short `DetClock`-bounded guided dive directly on the worker's already-factored
    /// warm [`session::LpSession`] and [`trail::BranchTrail`], restoring both trail and hot basis
    /// cleanly before returning.
    pub fn run_live_node_dive(
        &mut self,
        req: LiveNodeDiveRequest<'_>,
    ) -> Result<LiveNodeDiveResult, branch::BranchError> {
        let km = &req.spec.ctx.problems.kernel_model;
        let ncols = km.num_cols();
        if req.budget_sub_ticks == 0
            || ncols == 0
            || req.initial_primals.len() != ncols
            || clock::CancelToken::any_cancelled(req.cancel)
        {
            return Ok(LiveNodeDiveResult {
                candidate: None,
                spent_sub_ticks: 0,
                lp_sub_ticks: 0,
            });
        }

        let start_sub = self.runtime.clock.spent_sub_ticks();
        let start_stats = self.runtime.clock.stats();
        let replay_mode = if self
            .active_path
            .frames
            .last()
            .is_some_and(|f| f.node_id == req.node.id)
        {
            NodeReplayMode::InPlaceTip
        } else {
            NodeReplayMode::ReplayFromRoot
        };

        if replay_mode == NodeReplayMode::ReplayFromRoot {
            let scan_ops = req
                .spec
                .global_fixings
                .len()
                .saturating_add(req.node.payload.deltas.len());
            if scan_ops > 0 {
                self.runtime.clock.record_scan(scan_ops);
            }
            let mut incoming_global = std::mem::take(&mut self.scratch.incoming_global);
            path_cache::fill_valid_global_fixings(req.spec, &mut incoming_global);
            let rewind_res = self.active_path.rewind_to_lca(
                &mut self.relaxation,
                req.spec,
                &incoming_global,
                req.node,
            );
            self.scratch.incoming_global = incoming_global;
            rewind_res?;
            self.relaxation
                .propagator
                .record_pending_work(&mut self.runtime.clock);
        }

        let prev_synced = self.active_path.lp_trail_synced_len;
        let lp_hold = self.relaxation.lp.hold();
        let mark = self.relaxation.mark_all();

        let dive_res = self.run_live_node_dive_inner(&req, replay_mode);
        let candidate = self.finish_live_dive_cleanup(mark, &lp_hold, prev_synced, dive_res)?;
        let spent_sub_ticks = self
            .runtime
            .clock
            .spent_sub_ticks()
            .saturating_sub(start_sub);
        let diff = self.runtime.clock.stats().diff(&start_stats);
        let mut lp_counts = [0_u64; clock::CounterFamily::COUNT];
        for fam in [
            clock::CounterFamily::Engine,
            clock::CounterFamily::Factorisation,
            clock::CounterFamily::Update,
        ] {
            if let Some(dst) = lp_counts.get_mut(fam.index()) {
                *dst = diff.get(fam);
            }
        }
        let lp_sub_ticks = self
            .runtime
            .clock
            .weights()
            .price(&lp_counts)
            .min(spent_sub_ticks);

        Ok(LiveNodeDiveResult {
            candidate,
            spent_sub_ticks,
            lp_sub_ticks,
        })
    }

    pub(super) fn finish_live_dive_cleanup(
        &mut self,
        mark: super::ScopedTrailMark,
        lp_hold: &session::LpHold,
        prev_synced: usize,
        dive_res: Result<Option<state::IncumbentState>, branch::BranchError>,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let mut cleanup_err = self.relaxation.rollback_all(mark).err();
        if let Err(err) = self.relaxation.lp.resume(lp_hold)
            && cleanup_err.is_none()
        {
            cleanup_err = Some(branch::BranchError::Session(err));
        }
        self.relaxation.lp.settle_owed(&mut self.runtime.clock);
        self.active_path.lp_trail_synced_len = prev_synced;
        if let Err(err) = self.active_path.restore_active_tip(&mut self.relaxation)
            && cleanup_err.is_none()
        {
            cleanup_err = Some(err);
        }
        self.relaxation
            .propagator
            .record_pending_work(&mut self.runtime.clock);

        let candidate = dive_res?;
        if let Some(err) = cleanup_err {
            return Err(err);
        }

        Ok(candidate)
    }

    fn run_live_node_dive_inner(
        &mut self,
        req: &LiveNodeDiveRequest<'_>,
        replay_mode: NodeReplayMode,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let km = &req.spec.ctx.problems.kernel_model;
        let active_slot = req.spec.ctx.objective.active_slot;
        let mut frame = self
            .runtime
            .clock
            .push_bounded_frame_sub_ticks(req.budget_sub_ticks, req.stop_sub_ticks);
        let mut synced_len = self.active_path.lp_trail_synced_len;
        if replay_mode == NodeReplayMode::ReplayFromRoot {
            let start_delta = self
                .active_path
                .deltas
                .len()
                .min(req.node.payload.deltas.len());
            if !replay_node(
                req,
                start_delta,
                &mut self.relaxation,
                self.policies.mip,
                frame.clock_mut(),
            )? {
                let _ = frame.finish();
                return Ok(None);
            }
            synced_len = self.relaxation.trail.kernel().len();
        }

        let obj_coeffs = dive::objective_coeffs_f64_at(km, active_slot);
        frame.record(
            clock::CounterFamily::Scan,
            dive::objective_coeffs_ops(km, active_slot)
                .saturating_add(util::sat_u64(km.num_cols().saturating_mul(2))),
        );
        let open_int_cols = open_integer_columns(km, &self.relaxation.trail);
        let dive = LiveDive {
            req,
            step_params: speculative_step_params(req, &self.policies.mip.lp_bridge),
            pc_table: self.policies.branch_selector.table(),
            relax: &mut self.relaxation,
            obj_coeffs,
            primal: req.initial_primals.to_vec(),
            open_int_cols,
            synced_len,
            backtracks_left: 2,
        };
        let mut choices = std::mem::take(&mut self.scratch.live_dive_choices);
        let mut decisions = std::mem::take(&mut self.scratch.live_dive_decisions);
        let res = dive.run(&mut frame, &mut choices, &mut decisions);
        choices.clear();
        decisions.clear();
        self.scratch.live_dive_choices = choices;
        self.scratch.live_dive_decisions = decisions;

        let _ = frame.finish();
        res
    }
}

/// Replays the node's deltas from `start_delta` on and propagates to a fixpoint; returns `false`
/// when the node domain is empty.
fn replay_node(
    req: &LiveNodeDiveRequest<'_>,
    start_delta: usize,
    relax: &mut super::WorkerRelaxation,
    mip: policy::MipPolicy,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let mut pending = super::PendingWorkerOutput::default();
    if start_delta > 0 {
        let node_depth = req.node.tree.depth;
        let mut prev_depth = 0_u32;
        for (idx, &delta) in req.node.payload.deltas.iter().enumerate() {
            let target_depth = delta.resolved_depth(idx, prev_depth, node_depth);
            prev_depth = target_depth;
            if idx < start_delta {
                continue;
            }
            let delta_ok = if target_depth > relax.trail.depth() {
                replay_decision(relax, delta)?
            } else {
                trail::tighten_trail_and_lp(
                    &mut relax.trail,
                    &mut relax.lp,
                    &mut pending.metrics.tightenings,
                    (delta.column, delta.side, delta.value),
                    kernel_trail::TrailReason::Decision,
                    delta.origin,
                )?
            };
            if !delta_ok {
                return Ok(false);
            }
        }
    }

    let mut prop_st =
        sync::build_propagate_state(req.spec, req.node, relax, mip, &mut pending, None);
    if start_delta == 0 {
        explain::tighten_and_propagate_node(&mut prop_st, clock)
    } else {
        explain::propagate_remaining_fixpoints(&mut prop_st, clock)
    }
}

/// Opens a decision level for `delta` and mirrors it onto the LP bounds; returns `false` on a
/// conflict with the current box.
fn replay_decision(
    relax: &mut super::WorkerRelaxation,
    delta: trail::PendingBoundDelta,
) -> Result<bool, branch::BranchError> {
    let lit = kernel_trail::Literal::new(delta.column, delta.side, delta.value);
    let out = relax.trail.push_decision(lit, delta.origin).map_err(|_| {
        branch::BranchError::InvalidDomainBound {
            col: delta.column,
            lower: delta.value,
            upper: delta.value,
        }
    })?;
    if out == kernel_trail::TightenOutcome::Conflict {
        return Ok(false);
    }
    if out != kernel_trail::TightenOutcome::Tightened {
        return Ok(true);
    }
    if relax
        .lp
        .column_bounds(delta.column)
        .is_some_and(|cur| match delta.side {
            domain::Side::Lower => delta.value > cur.upper(),
            domain::Side::Upper => delta.value < cur.lower(),
        })
    {
        return Ok(false);
    }

    match relax
        .lp
        .tighten_column(delta.column, delta.side, delta.value)
        .map_err(branch::BranchError::Session)?
    {
        bound::Tightened::Applied | bound::Tightened::Unchanged => Ok(true),
        bound::Tightened::Empty => Err(branch::BranchError::Invariant(invariant::Error::new(
            &"branch::worker::live_dive::lp_box_desync",
        ))),
    }
}

/// Slots of the integer columns that `branch_trail` leaves unfixed.
fn open_integer_columns(km: &model::Model, branch_trail: &trail::BranchTrail) -> Vec<usize> {
    km.columns()
        .iter()
        .enumerate()
        .filter(|(_, col_spec)| {
            col_spec.integrality == column::Integrality::Integer
                && branch_trail
                    .bounds(col_spec.id)
                    .is_some_and(|b| b.lower() < b.upper())
        })
        .map(|(idx, _)| idx)
        .collect()
}

/// LP request and caps shared by every step, reserving budget to certify the final point when the
/// model has continuous columns.
fn speculative_step_params<'a>(
    req: &LiveNodeDiveRequest<'a>,
    lp_policy: &'a policy::LpBridgePolicy,
) -> live_dive_ops::SpeculativeStepParams<'a> {
    let ctx = req.spec.ctx;
    let km = &ctx.problems.kernel_model;
    let reserve_sub = if km.has_continuous_columns() {
        (req.budget_sub_ticks / 6).max(1)
    } else {
        0
    };
    let lp_cutoff = req
        .spec
        .incumbent_bound
        .and_then(|inc| ctx.objective.safe_lp_cutoff(&ctx.problems.problem, inc));

    live_dive_ops::SpeculativeStepParams {
        st: &ctx.problems.structure,
        level_id: ctx.objective.active_level,
        search_cap_sub: req.budget_sub_ticks.saturating_sub(reserve_sub).max(1),
        dive_pivots: u32::try_from(km.num_cols())
            .unwrap_or(u32::MAX)
            .clamp(256, 2_048),
        lp_policy,
        base_lp_req: session::LpRequest::from_policy(lp_policy)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly)
            .with_cutoff(lp_cutoff),
        cancel: req.cancel,
    }
}

/// One dive in progress on the worker's relaxation.
struct LiveDive<'a> {
    req: &'a LiveNodeDiveRequest<'a>,
    step_params: live_dive_ops::SpeculativeStepParams<'a>,
    pc_table: &'a branch::PseudocostTable,
    relax: &'a mut super::WorkerRelaxation,
    obj_coeffs: Vec<f64>,
    primal: Vec<f64>,
    open_int_cols: Vec<usize>,
    synced_len: usize,
    backtracks_left: usize,
}

impl LiveDive<'_> {
    /// Fixes columns step by step until the point is integral or the dive runs out of budget or
    /// decisions, returning the verified candidate.
    fn run(
        mut self,
        frame: &mut clock::ClockFrame<'_>,
        choices: &mut Vec<LiveDiveChoice>,
        decisions: &mut Vec<(column::Id, domain::Side, i64)>,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        for depth in 0_usize.. {
            if clock::CancelToken::any_cancelled(self.req.cancel) {
                break;
            }
            if frame.is_expired() {
                return self.certify_at_expiry(depth, frame);
            }

            live_dive_ops::fill_live_dive_choices(
                &LiveDiveChoiceContext {
                    spec: self.req.spec,
                    branch_trail: &self.relax.trail,
                    primal: &self.primal,
                    obj_coeffs: &self.obj_coeffs,
                    root_point: self.req.root_point,
                    incumbent_f64: self.req.incumbent_f64,
                    pc_table: self.pc_table,
                    arm: self.req.arm,
                },
                &mut self.open_int_cols,
                frame.clock_mut(),
                choices,
            );
            if choices.is_empty() {
                return self.certify(frame);
            }
            if self.is_spent(frame) || !self.advance(frame, choices, decisions)? {
                break;
            }
        }

        Ok(None)
    }

    fn is_spent(&self, frame: &clock::ClockFrame<'_>) -> bool {
        frame.is_expired() || frame.elapsed_sub_ticks() >= self.step_params.search_cap_sub
    }

    fn certify(
        &self,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        live_dive_ops::verify_live_dive_integral(
            self.req.spec,
            self.step_params.lp_policy,
            &self.relax.trail,
            &self.primal,
            self.req.cancel,
            frame.clock_mut(),
        )
    }

    /// The last step may have spent the budget on an integral point. Certifying it takes no LP on
    /// a pure-integer model; past an outer stop it lies beyond the work limit.
    fn certify_at_expiry(
        &self,
        depth: usize,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let km = &self.req.spec.ctx.problems.kernel_model;
        let past_outer_stop = self
            .req
            .stop_sub_ticks
            .is_some_and(|stop| frame.elapsed_sub_ticks() >= stop);
        if depth > 0
            && !past_outer_stop
            && !km.has_continuous_columns()
            && live_dive_ops::is_live_dive_integral(
                km,
                &self.relax.trail,
                &self.primal,
                &self.open_int_cols,
                frame.clock_mut(),
            )
        {
            return self.certify(frame);
        }

        Ok(None)
    }

    /// Applies the best choices as one batch, halving it on failure down to a single decision and
    /// then its alternative; returns `false` when no step succeeded.
    fn advance(
        &mut self,
        frame: &mut clock::ClockFrame<'_>,
        choices: &[LiveDiveChoice],
        decisions: &mut Vec<(column::Id, domain::Side, i64)>,
    ) -> Result<bool, branch::BranchError> {
        let columns = self.req.spec.ctx.problems.kernel_model.columns();
        let mut batch_size = if choices.len() <= 1 {
            1
        } else {
            (choices.len() / 8).clamp(1, 8).min(choices.len())
        };
        loop {
            if self.is_spent(frame) || clock::CancelToken::any_cancelled(self.req.cancel) {
                return Ok(false);
            }
            decisions.clear();
            let mut batch_valid = true;
            for choice in choices.iter().take(batch_size) {
                let Some(col_spec) = columns.get(choice.col) else {
                    batch_valid = false;
                    break;
                };
                decisions.push((col_spec.id, choice.primary_side, choice.primary_val));
            }
            if batch_valid && self.try_step(frame, decisions)? {
                return Ok(true);
            }
            if batch_size == 1 {
                return self.try_alternative(frame, choices);
            }
            batch_size = (batch_size / 2).max(1);
        }
    }

    /// Backtracks to the opposite side of the top choice while backtracks and budget remain.
    fn try_alternative(
        &mut self,
        frame: &mut clock::ClockFrame<'_>,
        choices: &[LiveDiveChoice],
    ) -> Result<bool, branch::BranchError> {
        if self.backtracks_left == 0 || frame.elapsed_sub_ticks() >= self.step_params.search_cap_sub
        {
            return Ok(false);
        }
        let Some(top) = choices.first() else {
            return Ok(false);
        };
        if top.alt_side == top.primary_side && top.alt_val == top.primary_val {
            return Ok(false);
        }
        let columns = self.req.spec.ctx.problems.kernel_model.columns();
        let Some(col_spec) = columns.get(top.col) else {
            return Ok(false);
        };
        self.backtracks_left = self.backtracks_left.saturating_sub(1);

        self.try_step(frame, &[(col_spec.id, top.alt_side, top.alt_val)])
    }

    /// Speculatively applies `decisions`, moving to the new LP point when it stays feasible.
    fn try_step(
        &mut self,
        frame: &mut clock::ClockFrame<'_>,
        decisions: &[(column::Id, domain::Side, i64)],
    ) -> Result<bool, branch::BranchError> {
        let Some(primal) = live_dive_ops::run_speculative_dive_step(
            self.relax,
            &mut self.synced_len,
            decisions,
            &self.step_params,
            frame,
        )?
        else {
            return Ok(false);
        };
        self.primal = primal;

        Ok(true)
    }
}
