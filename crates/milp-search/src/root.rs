//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{scheduler, verify as heur_verify};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate::branch::{reduced_costs, state, store, trail};
use crate::{self as search, commit, root_cuts, warm};

mod budgets;
pub(crate) mod heur_init;
mod heur_pass;
mod parallel;
pub(crate) mod schedule;
mod stage_before_lp;
mod stage_cuts;
mod stage_handoff;
mod stage_heuristics;
mod stage_heuristics_par;
mod stage_par_root;
#[cfg(test)]
mod tests;
pub(crate) mod types;

pub(super) struct RootStageCtx<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) held_levels: proof::HeldLevels<'a>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) has_frac_lazy: bool,
    pub(super) root_stage_cap_sub: Option<u64>,
    pub(super) prior_root_lp_sub_ticks: u64,
    pub(super) schedule: types::RootStageSchedule,
}

pub(super) struct RootStageMut<'a> {
    pub(super) cut_pool: &'a mut pool::CutPool,
    pub(super) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(super) global_clock: &'a mut clock::GlobalClock,
    pub(super) global_metrics: &'a mut metrics::Metrics,
    pub(super) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(super) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(super) observer: &'a mut dyn search::SearchObserver,
    pub(super) main_clk: &'a mut clock::DetClock,
    pub(super) best_incumbent: &'a mut Option<search::IncumbentRecord>,
    pub(super) verified_incumbents: &'a mut Vec<search::IncumbentRecord>,
    pub(super) resumed_completion: &'a mut heur_verify::CompletionAccount,
    pub(super) candidate_ray: &'a mut Option<proof::Ray>,
}

impl RootStageMut<'_> {
    /// Records `inc` and announces and adopts it when it beats the best incumbent, returning
    /// whether it did.
    fn accept_incumbent(
        &mut self,
        ctx: &state::LevelContext,
        inc: search::IncumbentRecord,
    ) -> bool {
        budgets::record_verified_incumbent(self.verified_incumbents, inc.clone());
        if !budgets::is_better_incumbent(ctx, &inc, self.best_incumbent.as_ref()) {
            return false;
        }
        commit::announce_incumbent(
            self.observer,
            ctx.objective.active_level,
            &inc,
            self.global_clock.cumulative_sub_ticks(),
        );
        search::adopt_incumbent(self.best_incumbent, inc);
        true
    }

    /// `Unbounded` outcome once the candidate ray is certified at the best incumbent.
    fn certify_unbounded(
        &mut self,
        rctx: &RootStageCtx<'_>,
    ) -> Result<Option<RootStageOutcome>, search::SearchError> {
        let (Some(inc), Some(ray)) = (self.best_incumbent.as_ref(), self.candidate_ray.as_ref())
        else {
            return Ok(None);
        };
        let certified = heur_pass::try_certify_unbounded_at_incumbent(
            rctx.ctx,
            rctx.ctx.objective.active_level,
            Some(ray),
            inc,
            rctx.held_levels,
            (rctx.mip_policy, rctx.cancel),
            (self.main_clk, self.global_clock),
        )?;

        Ok(certified.map(|ray| RootStageOutcome::Unbounded {
            ray: Some(ray),
            incumbent: Some(inc.clone()),
        }))
    }

    /// Whether `root_lb` reaches the best incumbent.
    fn gap_closed(&self, root_lb: Option<&number::Rational>) -> bool {
        matches!(
            (root_lb, self.best_incumbent.as_ref()),
            (Some(lb), Some(inc)) if *lb >= inc.point.objective
        )
    }

    /// `Optimal` outcome once `root_lb` reaches the best incumbent.
    fn close_gap(
        &self,
        ctx: &state::LevelContext,
        root_lb: Option<&number::Rational>,
        root_rc_raw: Option<&verify::RawReducedCostBundle>,
        before_lp_fixings: &[(problem::column::Id, domain::Side, i64)],
    ) -> Option<RootStageOutcome> {
        if !self.gap_closed(root_lb) {
            return None;
        }

        self.best_incumbent
            .as_ref()
            .map(|inc| RootStageOutcome::Optimal {
                dual_bound: inc.point.objective.clone(),
                incumbent: inc.clone(),
                root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                    ctx,
                    root_rc_raw,
                    self.fixings,
                    before_lp_fixings,
                ),
            })
    }

    /// Outcome of a root that is certified unbounded or has closed its gap. Lazy constraints on
    /// fractional points keep a closed gap open.
    fn settle(
        &mut self,
        rctx: &RootStageCtx<'_>,
        root_lb: Option<&number::Rational>,
        root_rc_raw: Option<&verify::RawReducedCostBundle>,
        before_lp_fixings: &[(problem::column::Id, domain::Side, i64)],
    ) -> Result<Option<RootStageOutcome>, search::SearchError> {
        if let Some(out) = self.certify_unbounded(rctx)? {
            return Ok(Some(out));
        }
        if rctx.has_frac_lazy {
            return Ok(None);
        }

        Ok(self.close_gap(rctx.ctx, root_lb, root_rc_raw, before_lp_fixings))
    }

    /// Re-solves `lp` for a stronger exact dual bound, charging the work to the root.
    fn polish_dual_bound(
        &mut self,
        rctx: &RootStageCtx<'_>,
        lp: &mut session::LpSession,
        root_lb: &mut Option<number::Rational>,
    ) {
        let mut delta = metrics::MetricsDelta::new();
        root_cuts::purge::polish_root_lp_dual_bound(
            rctx.ctx,
            rctx.mip_policy,
            lp,
            self.best_incumbent.as_ref().map(|i| &i.point.objective),
            root_lb,
            (self.main_clk, self.global_clock, &mut delta),
            rctx.cancel,
        );
        self.global_metrics.merge_delta(&delta);
    }

    /// Reports `root_lb` to the observer unless a limit has already stopped the solve.
    fn report_dual_bound(&mut self, rctx: &RootStageCtx<'_>, root_lb: Option<&number::Rational>) {
        if matches!(
            search::check_budget(rctx.mip_policy, self.global_clock, rctx.cancel),
            clock::CheckOutcome::Continue
        ) {
            search::report_dual_bound(
                self.observer,
                rctx.ctx.objective.active_level,
                root_lb,
                self.best_incumbent.as_ref().map(|i| &i.point.objective),
                self.global_clock.cumulative_sub_ticks(),
            );
        }
    }

    /// `Stopped` outcome that resumes at `point` in a later slice.
    fn suspend(
        &self,
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
        point: types::RootResumePoint,
        completion: heur_verify::CompletionAccount,
    ) -> RootStageOutcome {
        RootStageOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent: self.best_incumbent.clone(),
            root_reduced_costs,
            suspended: Some(Box::new(SuspendedRootStage {
                point,
                incumbent: self.best_incumbent.clone(),
                completion,
                candidate_ray: self.candidate_ray.clone(),
            })),
            candidate_ray: self.candidate_ray.clone(),
        }
    }
}

/// Suspended Node 0 state returned on [`RootStageOutcome::Stopped`] for cross-slice resume.
pub(crate) struct SuspendedRootStage {
    pub(crate) point: types::RootResumePoint,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    /// Completion account of the root heuristics, with any parked attempt.
    pub(crate) completion: heur_verify::CompletionAccount,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Frontier handoff payload returned inside [`RootStageOutcome::ReadyForTree`].
pub(crate) struct RootReadyState {
    pub(crate) model: types::RootModelState,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) bounds: types::RootPrimalDual,
    pub(crate) handoff: types::RootTreeHandoff,
    /// Completion account the tree heuristics of worker 0 adopt.
    pub(crate) completion: heur_verify::CompletionAccount,
}

/// Outcome produced after completing Node 0 before entering the epoch tree search loop.
pub(crate) enum RootStageOutcome {
    /// Optimal solution proven right at Node 0 (including integer + lazy callbacks).
    Optimal {
        incumbent: search::IncumbentRecord,
        dual_bound: number::Rational,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    },
    /// Root relaxation or cuts proved exact infeasibility.
    Infeasible,
    /// Root relaxation proved unboundedness with verified ray and optional base incumbent.
    Unbounded {
        ray: Option<proof::Ray>,
        incumbent: Option<search::IncumbentRecord>,
    },
    /// Solver hit work/cancel budget cleanly during Node 0.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        incumbent: Option<search::IncumbentRecord>,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
        suspended: Option<Box<SuspendedRootStage>>,
        candidate_ray: Option<proof::Ray>,
    },
    /// Node 0 finished and prepared initial frontier node(s) cleanly for EpochTreeSearch.
    ReadyForTree(Box<RootReadyState>),
}

/// Controls whether Stage 3 (`RootCuts`) executes immediately or checkpoints for the next slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RootCutSchedule {
    /// Run Stage 3 cutting planes during this [`run_root_stage`] call.
    #[default]
    RunInStage3,
    /// Run Stage 3 cutting planes while persisting LP and controller state if stopped mid-loop.
    RunInStage3Resumable,
    /// Checkpoint at [`types::RootResumePoint::RootCuts`] after Stage 2 when caller cuts are enabled.
    DeferToNextSlice,
}

/// Bundled immutable arguments invoking [`run_root_stage`].
pub(crate) struct RootStageRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) held_levels: proof::HeldLevels<'a>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) state: types::RootStageResume<'a>,
    pub(crate) schedule: types::RootStageSchedule,
}

/// Mutable search targets updated during [`run_root_stage`].
pub(crate) struct RootStageTargets<'a> {
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Executes the full Node 0 sequence, always preserving carried incumbents
/// across root-to-branch transitions regardless of gap width.
pub(crate) fn run_root_stage(
    req_in: RootStageRequest<'_>,
    targets: RootStageTargets<'_>,
) -> Result<RootStageOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let warm_basis = req_in.state.warm_basis;

    let mut best_incumbent = req_in.carried_incumbent;
    let mut resumed_completion = heur_verify::CompletionAccount::default();
    let mut candidate_ray: Option<proof::Ray> = None;
    let resume_point = req_in.state.resume.map(|r| {
        best_incumbent =
            budgets::merge_best_incumbent_for_ctx(ctx, best_incumbent.take(), r.incumbent);
        resumed_completion = r.completion;
        candidate_ray = r.candidate_ray;
        r.point
    });
    let mut verified_incumbents: Vec<search::IncumbentRecord> = Vec::new();
    if let Some(ref inc) = best_incumbent {
        budgets::record_verified_incumbent(&mut verified_incumbents, inc.clone());
    }
    let prior_root_lp_sub_ticks = req_in.state.prior_root_lp_sub_ticks;
    targets
        .global_metrics
        .merge_lp_cost(req_in.state.prior_lp_cost);

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, req_in.cancel)
    {
        return Ok(stopped_on_entry(
            reason,
            resume_point,
            best_incumbent,
            resumed_completion,
            candidate_ray,
        ));
    }

    let root_stage_cap_sub = budgets::effective_root_stage_cap_sub(mip_policy);
    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let has_frac_lazy = ctx
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let rctx = RootStageCtx {
        ctx,
        mip_policy,
        execution: req_in.execution,
        exact_held: req_in.exact_held,
        held_levels: req_in.held_levels,
        cancel: req_in.cancel,
        has_frac_lazy,
        root_stage_cap_sub,
        prior_root_lp_sub_ticks,
        schedule: req_in.schedule,
    };
    let mut rmut = RootStageMut {
        cut_pool: targets.cut_pool,
        fixings: targets.fixings,
        global_clock: targets.global_clock,
        global_metrics: targets.global_metrics,
        heur_scheduler: targets.heur_scheduler,
        heur_delta: targets.heur_delta,
        observer: targets.observer,
        main_clk: &mut main_clk,
        best_incumbent: &mut best_incumbent,
        verified_incumbents: &mut verified_incumbents,
        resumed_completion: &mut resumed_completion,
        candidate_ray: &mut candidate_ray,
    };

    let stage4_entry = match enter_stage4(&rctx, &mut rmut, resume_point, warm_basis)? {
        ControlFlow::Continue(entry) => *entry,
        ControlFlow::Break(out) => return Ok(*out),
    };
    let handoff_entry =
        match stage_heuristics::run_stage_heuristics(&rctx, &mut rmut, stage4_entry)? {
            stage_heuristics::HeuristicsStageOutcome::ContinueToHandoff(entry) => *entry,
            stage_heuristics::HeuristicsStageOutcome::EarlyReturn(out) => return Ok(*out),
        };

    stage_handoff::run_stage_handoff(&rctx, &mut rmut, handoff_entry)
}

/// `Stopped` outcome of a slice that ran out of budget before any work, keeping `point`.
fn stopped_on_entry(
    reason: clock::StopReason,
    point: Option<types::RootResumePoint>,
    incumbent: Option<search::IncumbentRecord>,
    completion: heur_verify::CompletionAccount,
    candidate_ray: Option<proof::Ray>,
) -> RootStageOutcome {
    RootStageOutcome::Stopped {
        reason,
        best_dual_bound: point.as_ref().and_then(budgets::resume_point_lb),
        incumbent: incumbent.clone(),
        root_reduced_costs: None,
        suspended: point.map(|point| {
            Box::new(SuspendedRootStage {
                point,
                incumbent,
                completion,
                candidate_ray: candidate_ray.clone(),
            })
        }),
        candidate_ray,
    }
}

/// Stage 4 inputs: restored from a stage-4 checkpoint, else produced by stages 1 to 3.
fn enter_stage4(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    resume_point: Option<types::RootResumePoint>,
    warm_basis: Option<warm::WarmBasis<'_>>,
) -> Result<ControlFlow<Box<RootStageOutcome>, Box<stage_cuts::Stage4Entry>>, search::SearchError> {
    let stage3_point = match resume_point {
        Some(types::RootResumePoint::Stage4 {
            before_lp_fixings,
            lowered,
            final_root_node,
            final_primals,
            root_basis,
            root_lb,
            root_rc_raw,
            zero_root_flags,
            root_heur_spent,
            stage4_completed_mask,
            stage_used,
            stage4_comp_used,
            parallel_pass_done,
            primary_lp,
        }) => {
            let suite_driver = heur_init::init_root_heur_suite(
                rctx.ctx,
                rctx.mip_policy,
                rmut.heur_scheduler,
                heur_init::RootHeurSeed {
                    lowered: &lowered,
                    root_basis: root_basis.as_ref(),
                    root_point: final_primals.clone(),
                    best_incumbent: rmut.best_incumbent.as_ref(),
                    root_prop: None,
                },
            );
            let warm_heur_basis = root_basis.clone();
            return Ok(ControlFlow::Continue(Box::new(stage_cuts::Stage4Entry {
                before_lp_fixings,
                lowered,
                final_root_node: *final_root_node,
                final_primals,
                root_basis,
                root_lb,
                root_rc_raw,
                zero_root_flags,
                suite_driver,
                warm_heur_basis,
                primary_lp_opt: primary_lp,
                resume: stage_cuts::Stage4ResumeState {
                    root_heur_spent,
                    completed_mask: stage4_completed_mask,
                    stage_used,
                    comp_used: stage4_comp_used,
                    parallel_done: parallel_pass_done,
                },
            })));
        }
        earlier => earlier,
    };

    let mut node_allocator = store::NodeAllocator::new(0, 1);
    let (entry, start) =
        match enter_stage3(rctx, rmut, stage3_point, warm_basis, &mut node_allocator)? {
            ControlFlow::Continue(entry) => entry,
            ControlFlow::Break(out) => return Ok(ControlFlow::Break(out)),
        };
    Ok(
        match stage_cuts::run_stage_cuts(rctx, rmut, *entry, start, &mut node_allocator)? {
            stage_cuts::CutsStageOutcome::ContinueToHeuristics(entry) => {
                ControlFlow::Continue(entry)
            }
            stage_cuts::CutsStageOutcome::EarlyReturn(out) => ControlFlow::Break(out),
        },
    )
}

/// Root relaxation and cut-loop start handed to stage 3.
type Stage3Start = (Box<stage_par_root::Stage3Entry>, stage_cuts::CutLoopStart);

/// Stage 3 inputs: restored from a cut-loop checkpoint, else produced by stages 1 and 2.
fn enter_stage3(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    resume_point: Option<types::RootResumePoint>,
    warm_basis: Option<warm::WarmBasis<'_>>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<ControlFlow<Box<RootStageOutcome>, Stage3Start>, search::SearchError> {
    let par_point = match resume_point {
        Some(types::RootResumePoint::RootCuts {
            before_lp_fixings,
            lowered,
            lp_primals,
            steering_primals,
            root_basis,
            root_lb,
            root_rc_raw,
            root_heur_spent,
            cut_session,
        }) => {
            let (primary_lp, root_trail, cut_state) = match cut_session {
                Some(sess) => (sess.primary_lp, sess.root_trail, sess.cut_loop_state),
                None => {
                    let seed = (root_basis.as_ref(), warm_basis);
                    let Some((lp, root_trail)) =
                        reopen_root_lp(rctx, rmut, &lowered, &before_lp_fixings, seed)?
                    else {
                        return Ok(ControlFlow::Break(Box::new(RootStageOutcome::Infeasible)));
                    };
                    (Box::new(lp), root_trail, None)
                }
            };
            let root_node = match cut_state.as_ref() {
                Some(st) => st.root_node.clone(),
                None => stage_par_root::root_node(root_lb.as_ref(), root_basis.as_ref()),
            };
            let suite_driver = heur_init::init_root_heur_suite(
                rctx.ctx,
                rctx.mip_policy,
                rmut.heur_scheduler,
                heur_init::RootHeurSeed {
                    lowered: &lowered,
                    root_basis: root_basis.as_ref(),
                    root_point: lp_primals.clone().or_else(|| steering_primals.clone()),
                    best_incumbent: rmut.best_incumbent.as_ref(),
                    root_prop: None,
                },
            );
            let entry = stage_par_root::Stage3Entry {
                before_lp_fixings,
                lowered,
                primary_lp,
                root_trail,
                lp_primals,
                steering_primals,
                root_basis,
                root_lb,
                root_rc_raw,
                suite_driver,
                root_heur_spent,
            };
            let start = stage_cuts::CutLoopStart {
                root_node,
                resumed: true,
                state: cut_state,
            };
            return Ok(ControlFlow::Continue((Box::new(entry), start)));
        }
        earlier => earlier,
    };

    let par_entry = match enter_par_root(rctx, rmut, par_point, warm_basis)? {
        ControlFlow::Continue(entry) => entry,
        ControlFlow::Break(out) => return Ok(ControlFlow::Break(out)),
    };
    Ok(
        match stage_par_root::run_stage_par_root(rctx, rmut, par_entry, node_allocator)? {
            stage_par_root::ParRootStageOutcome::ContinueToCuts(entry, root_node) => {
                let start = stage_cuts::CutLoopStart {
                    root_node: *root_node,
                    resumed: false,
                    state: None,
                };
                ControlFlow::Continue((entry, start))
            }
            stage_par_root::ParRootStageOutcome::EarlyReturn(out) => ControlFlow::Break(out),
        },
    )
}

/// Rebuilds the root LP and trail of a cut checkpoint that kept neither, loading the checkpoint's
/// basis before the caller's. Returns `None` when the implied fixings are infeasible.
fn reopen_root_lp(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    lowered: &Arc<direct::LoweredModel>,
    before_lp_fixings: &[(problem::column::Id, domain::Side, i64)],
    (root_basis, warm_basis): (Option<&basis::BasisState>, Option<warm::WarmBasis<'_>>),
) -> Result<Option<(session::LpSession, trail::BranchTrail)>, search::SearchError> {
    let km = &rctx.ctx.problems.kernel_model;
    let mut root_trail = trail::BranchTrail::from_model(km);
    if !budgets::apply_before_lp_fixings_to_trail(&mut root_trail, before_lp_fixings)? {
        return Ok(None);
    }
    let mut lp = session::LpSession::from_lowered(Arc::clone(lowered), rctx.mip_policy.lp_bridge);
    if rctx.ctx.objective.active_slot > 0 {
        lp.activate_objective(rctx.ctx.objective.active_slot)?;
    }
    if let Some(bas) = root_basis {
        let _ = crate::load_basis_or_cold(&mut lp, bas)?;
    } else if let Some(bas) = warm_basis {
        let _ = bas.load(&mut lp, km, rmut.main_clk)?;
    }

    Ok(Some((lp, root_trail)))
}

/// Stage 2 inputs: restored from a `ParRoot` checkpoint, else produced by stage 1.
fn enter_par_root<'a>(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    resume_point: Option<types::RootResumePoint>,
    warm_basis: Option<warm::WarmBasis<'a>>,
) -> Result<ControlFlow<Box<RootStageOutcome>, stage_par_root::ParRootEntry<'a>>, search::SearchError>
{
    if let Some(types::RootResumePoint::ParRoot {
        before_lp_fixings,
        lowered,
        root_basis,
        root_lb,
        root_heur_spent,
        deferred_walk,
    }) = resume_point
    {
        return Ok(ControlFlow::Continue(stage_par_root::ParRootEntry {
            before_lp_fixings,
            resumed_lowered: lowered,
            resumed_basis: root_basis,
            resumed_lb: root_lb,
            warm_basis,
            pre_lp_seed: None,
            root_prop: None,
            root_heur_spent,
            deferred_walk,
        }));
    }

    Ok(match stage_before_lp::run_stage_before_lp(rctx, rmut)? {
        stage_before_lp::BeforeLpStageOutcome::Continue(blp) => {
            ControlFlow::Continue(stage_par_root::ParRootEntry {
                before_lp_fixings: blp.before_lp_fixings,
                resumed_lowered: None,
                resumed_basis: None,
                resumed_lb: None,
                warm_basis,
                pre_lp_seed: blp.pre_lp_seed,
                root_prop: blp.root_prop,
                root_heur_spent: blp.root_heur_spent,
                deferred_walk: blp.deferred_walk,
            })
        }
        stage_before_lp::BeforeLpStageOutcome::EarlyReturn(out) => ControlFlow::Break(out),
    })
}
