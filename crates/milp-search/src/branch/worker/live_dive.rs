//! Credit-gated warm-basis live-node diving request, result, and step execution.

use milp_core::problem::column;
use milp_core::{clock, domain, invariant};
use milp_model::kernel::{dive, trail as kernel_trail};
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

/// Outcome returned by [`branch::dive_runner::NodeDiveRunner::run_live_node_dive`].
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
    pub(crate) fn run_live_node_dive_core(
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
                self.runtime.clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(scan_ops).unwrap_or(u64::MAX),
                );
            }
            let incoming_global = path_cache::collect_valid_global_fixings(req.spec);
            self.active_path.rewind_to_lca(
                &mut self.relaxation,
                req.spec,
                &incoming_global,
                req.node,
            )?;
            self.relaxation
                .propagator
                .record_pending_work(&mut self.runtime.clock);
        }

        let prev_synced = self.active_path.lp_trail_synced_len;
        let lp_hold = self.relaxation.lp.hold();
        let t_mark = self.relaxation.trail.mark();
        let p_mark = self.relaxation.propagator.mark();
        let lp_mark = self.relaxation.lp.mark();

        let dive_res = self.run_live_node_dive_inner(&req, replay_mode);
        let candidate = self.finish_live_dive_cleanup(
            t_mark,
            p_mark,
            lp_mark,
            &lp_hold,
            prev_synced,
            dive_res,
        )?;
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
        t_mark: trail::BranchTrailMark,
        p_mark: milp_model::kernel::propagation::Checkpoint,
        lp_mark: milp_simplex::session::trail::Mark,
        lp_hold: &session::LpHold,
        prev_synced: usize,
        dive_res: Result<Option<state::IncumbentState>, branch::BranchError>,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let mut cleanup_err: Option<branch::BranchError> = None;
        self.relaxation.trail.rollback_to(t_mark);
        self.relaxation.propagator.rollback_to(p_mark);
        if let Err(err) = self.relaxation.lp.undo(lp_mark) {
            cleanup_err = Some(branch::BranchError::Session(err));
        }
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

    pub(super) fn run_live_node_dive_inner(
        &mut self,
        req: &LiveNodeDiveRequest<'_>,
        replay_mode: NodeReplayMode,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let km = &req.spec.ctx.problems.kernel_model;
        let st = &req.spec.ctx.problems.structure;
        let level_id = req.spec.ctx.objective.active_level;
        let active_slot = req.spec.ctx.objective.active_slot;
        let ncols = km.num_cols();

        let mut frame = self
            .runtime
            .clock
            .push_bounded_frame_sub_ticks(req.budget_sub_ticks, req.stop_sub_ticks);
        let mut local_synced_len = self.active_path.lp_trail_synced_len;
        if replay_mode == NodeReplayMode::ReplayFromRoot {
            let start_delta = self
                .active_path
                .deltas
                .len()
                .min(req.node.payload.deltas.len());
            let mut replay_pending = super::PendingWorkerOutput::default();
            let prop_ok =
                if start_delta == 0 {
                    let mut prop_st = sync::build_propagate_state(
                        req.spec,
                        req.node,
                        &mut self.relaxation,
                        self.policies.mip,
                        &mut replay_pending,
                        None,
                    );
                    explain::tighten_and_propagate_node(&mut prop_st, frame.clock_mut())?
                } else {
                    let node_depth = req.node.tree.depth;
                    let mut prev_depth = 0_u32;
                    let mut delta_ok = true;
                    for (idx, &delta) in req.node.payload.deltas.iter().enumerate() {
                        let target_depth = delta.resolved_depth(idx, prev_depth, node_depth);
                        prev_depth = target_depth;
                        if idx < start_delta {
                            continue;
                        }
                        if target_depth > self.relaxation.trail.depth() {
                            let lit =
                                kernel_trail::Literal::new(delta.column, delta.side, delta.value);
                            let out = self
                                .relaxation
                                .trail
                                .push_decision(lit, delta.origin)
                                .map_err(|_| branch::BranchError::InvalidDomainBound {
                                    col: delta.column,
                                    lower: delta.value,
                                    upper: delta.value,
                                })?;
                            if out == kernel_trail::TightenOutcome::Conflict {
                                delta_ok = false;
                                break;
                            }
                            if out == kernel_trail::TightenOutcome::Tightened {
                                if self.relaxation.lp.column_bounds(delta.column).is_some_and(
                                    |cur| match delta.side {
                                        domain::Side::Lower => delta.value > cur.upper(),
                                        domain::Side::Upper => delta.value < cur.lower(),
                                    },
                                ) {
                                    delta_ok = false;
                                    break;
                                }
                                match self
                                    .relaxation
                                    .lp
                                    .tighten_column(delta.column, delta.side, delta.value)
                                    .map_err(branch::BranchError::Session)?
                                {
                                    bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                                    bound::Tightened::Empty => {
                                        return Err(branch::BranchError::Invariant(
                                            invariant::Error::new(
                                                &"branch::worker::live_dive::lp_box_desync",
                                            ),
                                        ));
                                    }
                                }
                            }
                        } else if !trail::tighten_trail_and_lp(
                            &mut self.relaxation.trail,
                            &mut self.relaxation.lp,
                            &mut replay_pending.metrics.tightenings,
                            (delta.column, delta.side, delta.value),
                            kernel_trail::TrailReason::Decision,
                            delta.origin,
                        )? {
                            delta_ok = false;
                            break;
                        }
                    }
                    if !delta_ok {
                        false
                    } else {
                        let mut prop_st = sync::build_propagate_state(
                            req.spec,
                            req.node,
                            &mut self.relaxation,
                            self.policies.mip,
                            &mut replay_pending,
                            None,
                        );
                        explain::propagate_remaining_fixpoints(&mut prop_st, frame.clock_mut())?
                    }
                };
            if !prop_ok {
                let _ = frame.finish();
                return Ok(None);
            }
            local_synced_len = self.relaxation.trail.kernel().len();
        }

        let obj_coeffs = dive::objective_coeffs_f64_at(km, active_slot);
        frame.record(
            clock::CounterFamily::Scan,
            dive::objective_coeffs_ops(km, active_slot)
                .saturating_add(u64::try_from(ncols.saturating_mul(2)).unwrap_or(u64::MAX)),
        );
        let mut cur_primal = req.initial_primals.to_vec();
        let mut open_int_cols: Vec<usize> = km
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, col_spec)| {
                col_spec.integrality == column::Integrality::Integer
                    && self
                        .relaxation
                        .trail
                        .bounds(col_spec.id)
                        .is_some_and(|b| b.lower() < b.upper())
            })
            .map(|(idx, _)| idx)
            .collect();

        let reserve_sub = if km.has_continuous_columns() {
            (req.budget_sub_ticks / 6).max(1)
        } else {
            0
        };
        let search_cap_sub = req.budget_sub_ticks.saturating_sub(reserve_sub).max(1);
        let lp_cutoff = req.spec.incumbent_bound.and_then(|inc| {
            req.spec
                .ctx
                .objective
                .safe_lp_cutoff(&req.spec.ctx.problems.problem, inc)
        });
        let dive_pivots = u32::try_from(ncols).unwrap_or(u32::MAX).clamp(256, 2_048);
        let lp_policy = &self.policies.mip.lp_bridge;
        let base_lp_req = session::LpRequest::from_policy(lp_policy)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly)
            .with_cutoff(lp_cutoff);

        let mut backtracks_left = 2_usize;
        let mut found_candidate: Option<state::IncumbentState> = None;

        for _depth in 0_usize.. {
            if frame.is_expired() || clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }

            let choices = {
                let choice_ctx = LiveDiveChoiceContext {
                    spec: req.spec,
                    branch_trail: &self.relaxation.trail,
                    primal: &cur_primal,
                    obj_coeffs: &obj_coeffs,
                    root_point: req.root_point,
                    incumbent_f64: req.incumbent_f64,
                    pc_table: self.policies.branch_selector.table(),
                    arm: req.arm,
                };
                live_dive_ops::collect_live_dive_choices(
                    &choice_ctx,
                    &mut open_int_cols,
                    frame.clock_mut(),
                )
            };

            if choices.is_empty() {
                found_candidate = live_dive_ops::verify_live_dive_integral(
                    req.spec,
                    &self.policies.mip.lp_bridge,
                    &self.relaxation.trail,
                    &cur_primal,
                    req.cancel,
                    frame.clock_mut(),
                );
                break;
            }

            if frame.is_expired() || frame.elapsed_sub_ticks() >= search_cap_sub {
                break;
            }

            let mut batch_size = if choices.len() <= 1 {
                1
            } else {
                (choices.len() / 8).clamp(1, 8).min(choices.len())
            };
            let mut step_ok = false;

            loop {
                if frame.is_expired()
                    || frame.elapsed_sub_ticks() >= search_cap_sub
                    || clock::CancelToken::any_cancelled(req.cancel)
                {
                    break;
                }

                let step_t_mark = self.relaxation.trail.mark();
                let step_p_mark = self.relaxation.propagator.mark();
                let step_lp_mark = self.relaxation.lp.mark();
                let step_synced = local_synced_len;

                let mut push_ok = true;
                for choice in choices.iter().take(batch_size) {
                    let Some(col_spec) = km.columns().get(choice.col) else {
                        push_ok = false;
                        break;
                    };
                    let lit = kernel_trail::Literal::new(
                        col_spec.id,
                        choice.primary_side,
                        choice.primary_val,
                    );
                    if self
                        .relaxation
                        .trail
                        .push_decision(lit, trail::BoxOrigin::Exact)
                        == Ok(kernel_trail::TightenOutcome::Conflict)
                    {
                        push_ok = false;
                        break;
                    }
                }

                let rem_search = search_cap_sub.saturating_sub(frame.elapsed_sub_ticks());
                let prop_ok = push_ok
                    && live_dive_ops::propagate_live_dive_step(
                        &mut self.relaxation,
                        st,
                        level_id,
                        rem_search,
                        frame.clock_mut(),
                    );
                let mut synced_tight = 0_u64;
                let sync_ok = prop_ok
                    && trail::sync_trail_entries_to_lp(
                        &self.relaxation.trail,
                        local_synced_len,
                        &mut self.relaxation.lp,
                        &mut synced_tight,
                    )?;
                if sync_ok {
                    local_synced_len = self.relaxation.trail.kernel().len();
                    let rem_lp = search_cap_sub
                        .saturating_sub(frame.elapsed_sub_ticks())
                        .max(1);
                    let step_req = base_lp_req.with_budget(
                        policy::PositiveCount::new(dive_pivots, "live_dive_pivots")
                            .unwrap_or(lp_policy.max_node_pivots),
                        policy::DetBudget::from_sub_ticks(rem_lp).min(lp_policy.node_work_cap),
                    );
                    if let session::LpOutcome::Optimal { primal, .. } =
                        self.relaxation
                            .lp
                            .solve(step_req, req.cancel, frame.clock_mut())?
                    {
                        cur_primal = primal;
                        step_ok = true;
                        break;
                    }
                }

                self.relaxation.trail.rollback_to(step_t_mark);
                self.relaxation.propagator.rollback_to(step_p_mark);
                self.relaxation.lp.undo(step_lp_mark)?;
                local_synced_len = step_synced;

                if batch_size > 1 {
                    batch_size = (batch_size / 2).max(1);
                    continue;
                }
                if backtracks_left == 0 || frame.elapsed_sub_ticks() >= search_cap_sub {
                    break;
                }
                let Some(top) = choices.first().copied() else {
                    break;
                };
                if top.alt_side == top.primary_side && top.alt_val == top.primary_val {
                    break;
                }
                let Some(col_spec) = km.columns().get(top.col) else {
                    break;
                };
                backtracks_left = backtracks_left.saturating_sub(1);

                let alt_t_mark = self.relaxation.trail.mark();
                let alt_p_mark = self.relaxation.propagator.mark();
                let alt_lp_mark = self.relaxation.lp.mark();
                let alt_synced = local_synced_len;
                let alt_lit = kernel_trail::Literal::new(col_spec.id, top.alt_side, top.alt_val);
                let alt_push = self
                    .relaxation
                    .trail
                    .push_decision(alt_lit, trail::BoxOrigin::Exact)
                    != Ok(kernel_trail::TightenOutcome::Conflict);
                let alt_rem = search_cap_sub.saturating_sub(frame.elapsed_sub_ticks());
                let alt_prop = alt_push
                    && live_dive_ops::propagate_live_dive_step(
                        &mut self.relaxation,
                        st,
                        level_id,
                        alt_rem,
                        frame.clock_mut(),
                    );
                let mut alt_tight = 0_u64;
                if alt_prop
                    && trail::sync_trail_entries_to_lp(
                        &self.relaxation.trail,
                        local_synced_len,
                        &mut self.relaxation.lp,
                        &mut alt_tight,
                    )?
                {
                    local_synced_len = self.relaxation.trail.kernel().len();
                    let rem_lp = search_cap_sub
                        .saturating_sub(frame.elapsed_sub_ticks())
                        .max(1);
                    let step_req = base_lp_req.with_budget(
                        policy::PositiveCount::new(dive_pivots, "live_dive_pivots")
                            .unwrap_or(lp_policy.max_node_pivots),
                        policy::DetBudget::from_sub_ticks(rem_lp).min(lp_policy.node_work_cap),
                    );
                    if let session::LpOutcome::Optimal { primal, .. } =
                        self.relaxation
                            .lp
                            .solve(step_req, req.cancel, frame.clock_mut())?
                    {
                        cur_primal = primal;
                        step_ok = true;
                        break;
                    }
                }

                self.relaxation.trail.rollback_to(alt_t_mark);
                self.relaxation.propagator.rollback_to(alt_p_mark);
                self.relaxation.lp.undo(alt_lp_mark)?;
                local_synced_len = alt_synced;
                break;
            }

            if !step_ok {
                break;
            }
        }

        let _ = frame.finish();
        Ok(found_candidate)
    }
}
