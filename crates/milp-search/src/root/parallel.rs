//! Parallel Stage-4 worker dispatch and metric-delta aggregation.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::{clock, exec, space};
use milp_exact::number;
use milp_heur::{self as heur, scheduler, suite};
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use super::budgets;
use super::heur_pass;
use super::schedule;
use crate::branch::state;
use crate::node_tasks::candidates;
use crate::{self as search, commit, node_tasks, waves, worker_budget};

pub(super) struct Stage4WorkerOutput {
    pub(super) worker: clock::WorkerId,
    pub(super) candidates: Vec<search::IncumbentRecord>,
    pub(super) heur_delta: scheduler::SchedulerDelta,
    pub(super) total_spent_sub_ticks: u64,
    pub(super) comp_spent_sub_ticks: u64,
    pub(super) root_heur_sub_ticks: u64,
    pub(super) sub_mip_sub_ticks: u64,
    pub(super) heur_lp_sub_ticks: u64,
    pub(super) clock_delta: clock::ClockDelta,
    pub(super) stopped_by_stop_frame: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stage4ParallelSpend {
    pub(super) total_spent_sub_ticks: u64,
    pub(super) comp_spent_sub_ticks: u64,
    pub(super) hit_global_stop: bool,
    pub(super) ran_roles: bool,
}

pub(super) struct Stage4Relaxation<'a> {
    pub(super) lowered: &'a Arc<direct::LoweredModel>,
    pub(super) warm_basis: Option<&'a basis::BasisState>,
    pub(super) final_primals: Option<&'a Vec<f64>>,
    pub(super) root_lb: Option<&'a number::Rational>,
    pub(super) best_incumbent: Option<&'a search::IncumbentRecord>,
}

pub(super) struct Stage4WorkPlan<'a> {
    pub(super) pool_entries: &'a [heur::PrimalCandidate],
    pub(super) roles: &'a [schedule::Stage4WorkerRole],
    pub(super) w_ref: u64,
    pub(super) rem_stage4_comp: u64,
    pub(super) remaining_root_cap: Option<u64>,
}

pub(super) struct Stage4ParallelContext<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) relax: Stage4Relaxation<'a>,
    pub(super) plan: Stage4WorkPlan<'a>,
}

// Collects a worker's verified records on its own clock, each one tightening its cutoff.
struct WorkerVerifyHost<'a> {
    ctx: &'a state::LevelContext,
    mip_policy: &'a policy::MipPolicy,
    exact_held: &'a [number::Rational],
    discovery: search::Discovery,
    found_work_sub_ticks: u64,
    stop_at: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
    bound: Option<number::Rational>,
    verified: Vec<search::IncumbentRecord>,
}

impl candidates::VerifyHost for WorkerVerifyHost<'_> {
    fn remaining(&self, clk: &clock::DetClock) -> Option<u64> {
        self.stop_at
            .map(|stop| stop.saturating_sub(clk.spent_sub_ticks()))
    }

    fn input(&self) -> node_tasks::HeurEvalInput<'_> {
        node_tasks::HeurEvalInput {
            ctx: self.ctx,
            mip_policy: self.mip_policy,
            incumbent_bound: self.bound.as_ref(),
            incumbent_rank: None,
            held_limits: self.exact_held,
            found_at_node: 0,
            found_work_sub_ticks: self.found_work_sub_ticks,
            discovery: self.discovery,
            cancel: self.cancel,
        }
    }

    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()> {
        let objective = &record.point.objective;
        if self.bound.as_ref().is_none_or(|bound| objective < bound) {
            self.bound = Some(objective.clone());
        }
        self.verified.push(record);
        ControlFlow::Continue(())
    }
}

/// Snapshot every worker of the batch reads, so the split into waves never changes a result.
struct WorkerSnapshot {
    ctx: Arc<state::LevelContext>,
    mip_policy: policy::MipPolicy,
    lowered: Arc<direct::LoweredModel>,
    root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    pre_lp_seed: Option<Arc<[i64]>>,
    warm_basis: Option<basis::BasisState>,
    final_primals: Option<Vec<f64>>,
    root_lb: Option<number::Rational>,
    inc_bound: Option<number::Rational>,
    exact_held: Arc<[number::Rational]>,
    pool_entries: Arc<[heur::PrimalCandidate]>,
    metrics: metrics::Metrics,
    regime: regime::SearchRegime,
    scheduler: scheduler::HeurScheduler,
    roles: Arc<[schedule::Stage4WorkerRole]>,
    workers: usize,
    w_ref: u64,
    no_root_stage_cap: bool,
    comp_headroom: u64,
    found_work_sub_ticks: u64,
    discovery: search::Discovery,
    cancel: Option<clock::CancelToken>,
}

/// What the roles of one worker found and spent so far.
#[derive(Default)]
struct WorkerTally {
    candidates: Vec<heur::PrimalCandidate>,
    heur_delta: scheduler::SchedulerDelta,
    spent: u64,
    comp_spent: u64,
    sub_mip: u64,
    heur_lp: u64,
    stopped_by_stop_frame: bool,
}

impl WorkerSnapshot {
    /// Runs the roles of worker `wid` in order, then verifies their candidates, all on the
    /// worker's own clock.
    fn run_worker(
        &self,
        wid: clock::WorkerId,
        worker_stop: Option<u64>,
    ) -> Result<Stage4WorkerOutput, search::SearchError> {
        let weights = self.mip_policy.execution.family_weights();
        let mut clk = clock::DetClock::new(wid, weights);
        let mut worker_suite = self.build_suite();
        let relaxed = self
            .final_primals
            .as_ref()
            .map(|prims| space::Relaxed::new(prims.clone()));

        let mut tally = WorkerTally::default();
        for role_idx in schedule::stage4_worker_role_indices(wid, self.workers, self.roles.len()) {
            let Some(role) = self.roles.get(role_idx).copied() else {
                continue;
            };
            // Per-worker stop frame of this wave, never a role budget.
            let stop_cap = worker_stop.map(|ws| ws.saturating_sub(tally.spent));
            let relaxation = relaxed.as_ref();
            let flow = self.run_role(
                role,
                stop_cap,
                relaxation,
                &mut worker_suite,
                &mut clk,
                &mut tally,
            )?;
            if flow.is_break() {
                break;
            }
        }
        let root_heur_sub_ticks = tally.spent.saturating_sub(tally.sub_mip);

        let verify_t0 = clk.spent_sub_ticks();
        let cancel = self.cancel.as_ref();
        let mut host = WorkerVerifyHost {
            ctx: &self.ctx,
            mip_policy: &self.mip_policy,
            exact_held: &self.exact_held,
            discovery: self.discovery,
            found_work_sub_ticks: self.found_work_sub_ticks,
            stop_at: worker_stop,
            cancel,
            bound: self.inc_bound.clone(),
            verified: Vec::new(),
        };
        if !tally.stopped_by_stop_frame {
            let cands = tally.candidates;
            let end = candidates::verify_candidates_bounded(&mut clk, cands, cancel, &mut host);
            tally.stopped_by_stop_frame = end == candidates::VerifyEnd::Expired;
        }
        let verify_spent = clk.spent_sub_ticks().saturating_sub(verify_t0);

        Ok(Stage4WorkerOutput {
            worker: wid,
            candidates: host.verified,
            heur_delta: tally.heur_delta,
            total_spent_sub_ticks: tally.spent.saturating_add(verify_spent),
            comp_spent_sub_ticks: tally.comp_spent,
            root_heur_sub_ticks: root_heur_sub_ticks.saturating_add(verify_spent),
            sub_mip_sub_ticks: tally.sub_mip,
            heur_lp_sub_ticks: tally.heur_lp,
            clock_delta: clk.take_delta(),
            stopped_by_stop_frame: tally.stopped_by_stop_frame,
        })
    }

    fn build_suite(&self) -> Box<suite::HeurSuite> {
        let km = &self.ctx.problems.kernel_model;
        let mut worker_suite =
            suite::HeurSuite::new_boxed(self.mip_policy.heur, self.mip_policy.lp_bridge);
        worker_suite.scheduler = self.scheduler.clone();
        worker_suite.set_shared_model(Some(Arc::clone(km)));
        worker_suite.set_root_propagation(self.root_prop.clone());
        worker_suite.set_pre_lp_seed(self.pre_lp_seed.as_deref().map(<[i64]>::to_vec));
        worker_suite.set_lowered_model(Some(Arc::clone(&self.lowered)));
        worker_suite.set_warm_basis(self.warm_basis.clone());
        worker_suite.set_root_point(self.final_primals.clone());
        worker_suite.set_lp_cost_hint_sub_ticks(self.w_ref);
        worker_suite.set_dual_bound(
            self.root_lb
                .as_ref()
                .map(number::Rational::to_f64_lossy)
                .filter(|v| v.is_finite()),
        );
        for cand in self.pool_entries.iter() {
            worker_suite.pool.insert(km, cand.clone());
        }

        worker_suite
    }

    /// Runs one role into `tally`, breaking once the worker's stop frame or a cancellation ends it.
    fn run_role(
        &self,
        role: schedule::Stage4WorkerRole,
        stop_cap: Option<u64>,
        relaxation: Option<&space::Relaxed>,
        worker_suite: &mut suite::HeurSuite,
        clk: &mut clock::DetClock,
        tally: &mut WorkerTally,
    ) -> Result<ControlFlow<()>, search::SearchError> {
        let search_budget = role.budget_sub_ticks.max(1);
        let worker_comp = worker_budget::stage4_role_worker_comp(
            role.uses_completion_headroom(),
            self.no_root_stage_cap,
            self.comp_headroom,
        );
        let unclipped_frame_cap = search_budget.saturating_add(worker_comp);
        if unclipped_frame_cap == 0 {
            return Ok(ControlFlow::Break(()));
        }
        if stop_cap == Some(0) {
            tally.stopped_by_stop_frame = true;
            return Ok(ControlFlow::Break(()));
        }
        if clock::CancelToken::any_cancelled(self.cancel.as_ref()) {
            return Ok(ControlFlow::Break(()));
        }
        let t0 = clk.spent_sub_ticks();
        let mut frame = clk.push_bounded_frame_sub_ticks(unclipped_frame_cap, stop_cap);
        let sub_solver =
            crate::sub_solve::SUB_SOLVER.with_ablation(self.scheduler.ablation_overrides());
        let req = suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: &self.ctx.problems.kernel_model,
            active_slot: self.ctx.objective.active_slot,
            relaxation,
            structure: Some(&self.ctx.problems.structure),
            regime: self.regime,
            metrics: &self.metrics,
            stage_budget_sub_ticks: Some(search_budget),
            cancel: self.cancel.as_ref(),
            selected_rules: Some(role.rules),
            sub_presolver: None,
            sub_solver: Some(&sub_solver),
        };
        tally
            .candidates
            .extend(worker_suite.run_stage(req, frame.clock_mut())?);
        let frame_expired = frame.is_expired();
        let _ = frame.finish();
        tally.heur_delta.merge(&worker_suite.take_last_delta());
        let role_spent = clk.spent_sub_ticks().saturating_sub(t0);
        let sw = worker_suite.last_stage_work();
        tally.spent = tally.spent.saturating_add(role_spent);
        tally.comp_spent = tally
            .comp_spent
            .saturating_add(role_spent.saturating_sub(search_budget));
        tally.sub_mip = tally
            .sub_mip
            .saturating_add(sw.sub_mip_sub_ticks.min(role_spent));
        tally.heur_lp = tally.heur_lp.saturating_add(sw.heur_lp_sub_ticks);
        if worker_budget::frame_stopped_by_stop_cap(
            unclipped_frame_cap,
            stop_cap,
            frame_expired,
            true,
        ) {
            tally.stopped_by_stop_frame = true;
            return Ok(ControlFlow::Break(()));
        }

        Ok(ControlFlow::Continue(()))
    }
}

pub(super) fn run_parallel_stage4_workers(
    par: Stage4ParallelContext<'_>,
    targets: heur_pass::RootIncumbentTargets<'_>,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Result<Stage4ParallelSpend, search::SearchError> {
    if par.plan.roles.is_empty() || clock::CancelToken::any_cancelled(par.cancel) {
        return Ok(Stage4ParallelSpend::default());
    }
    let global_rem = search::remaining_work_sub_ticks(par.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok(Stage4ParallelSpend::default());
    }

    let pre_lp_seed = targets.suite.take_pre_lp_seed();
    let snapshot = snapshot_for_workers(
        &par,
        &targets,
        pre_lp_seed.as_deref(),
        (global_clock, global_metrics),
    );
    let planned_caps = planned_worker_caps(&snapshot);
    let wave_batch = run_stage4_waves(
        par.execution,
        par.cancel,
        &planned_caps,
        global_rem,
        Arc::new(move |wid: clock::WorkerId, stop: Option<u64>| snapshot.run_worker(wid, stop)),
        |w| (w.worker, w.clock_delta.sub_ticks(), w.stopped_by_stop_frame),
    );
    targets.suite.set_pre_lp_seed(pre_lp_seed);

    Ok(merge_worker_outputs(
        &par,
        targets,
        wave_batch?,
        global_rem,
        (global_clock, global_metrics),
    ))
}

/// Completion headroom of each completion-using role of the batch.
fn role_completion_headroom(par: &Stage4ParallelContext<'_>, metrics: &metrics::Metrics) -> u64 {
    let km = &par.ctx.problems.kernel_model;
    let no_root_stage_cap = par.plan.remaining_root_cap.is_none();
    let has_continuous = heur::verify::has_continuous_columns(km);
    let sibling_cap = if no_root_stage_cap && has_continuous {
        milp_heur::adapter::sibling_completion_cap_for_policy(
            km,
            metrics,
            &par.mip_policy.lp_bridge,
            Some(par.plan.w_ref),
        )
    } else {
        0
    };

    budgets::parallel_stage4_per_role_comp(
        par.plan.roles,
        sibling_cap,
        par.plan.rem_stage4_comp,
        has_continuous,
        no_root_stage_cap,
    )
}

fn snapshot_for_workers(
    par: &Stage4ParallelContext<'_>,
    targets: &heur_pass::RootIncumbentTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
    (global_clock, global_metrics): (&clock::GlobalClock, &metrics::Metrics),
) -> WorkerSnapshot {
    let num_workers = usize::from(par.execution.workers().get()).max(1);

    WorkerSnapshot {
        ctx: Arc::clone(par.ctx),
        mip_policy: *par.mip_policy,
        lowered: Arc::clone(par.relax.lowered),
        root_prop: targets.suite.root_propagation(),
        pre_lp_seed: pre_lp_seed.map(Arc::from),
        warm_basis: par.relax.warm_basis.cloned(),
        final_primals: par.relax.final_primals.cloned(),
        root_lb: par.relax.root_lb.cloned(),
        inc_bound: par.relax.best_incumbent.map(|i| i.point.objective.clone()),
        exact_held: Arc::from(par.exact_held),
        pool_entries: Arc::from(par.plan.pool_entries),
        metrics: global_metrics.clone(),
        regime: budgets::root_heur_regime(
            par.relax.root_lb,
            par.relax.best_incumbent,
            global_metrics,
            targets.heur_scheduler,
        ),
        scheduler: targets.heur_scheduler.clone(),
        roles: Arc::from(par.plan.roles),
        workers: num_workers.min(par.plan.roles.len()).max(1),
        w_ref: par.plan.w_ref,
        no_root_stage_cap: par.plan.remaining_root_cap.is_none(),
        comp_headroom: role_completion_headroom(par, global_metrics),
        found_work_sub_ticks: global_clock.level_sub_ticks(),
        discovery: search::Discovery::new(
            heur::ExecutionStage::Root,
            metrics::Phase::RootHeuristics,
            global_clock.cumulative_sub_ticks(),
        ),
        cancel: par.cancel.cloned(),
    }
}

fn planned_worker_caps(snapshot: &WorkerSnapshot) -> Vec<u64> {
    let role_budgets: Vec<(u64, bool)> = snapshot
        .roles
        .iter()
        .map(|r| (r.budget_sub_ticks, r.uses_completion_headroom()))
        .collect();
    let verify_reserve = worker_budget::stage4_verify_reserve_sub_ticks(
        &snapshot.mip_policy.execution.family_weights(),
        &snapshot.ctx.problems.kernel_model,
    );

    worker_budget::stage4_worker_planned_caps(
        snapshot.workers,
        &role_budgets,
        snapshot.no_root_stage_cap,
        snapshot.comp_headroom,
        verify_reserve,
    )
}

/// Merges the batch in `WorkerId` order into the clock, metrics, scheduler, and incumbents.
fn merge_worker_outputs(
    par: &Stage4ParallelContext<'_>,
    targets: heur_pass::RootIncumbentTargets<'_>,
    batch: WaveBatch<Stage4WorkerOutput>,
    global_rem: Option<u64>,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Stage4ParallelSpend {
    let sorted = batch.outputs;
    // Canonical time stamp of the batch: workers count one after the other in `WorkerId` order.
    let mut stamp_sub_ticks = global_clock.cumulative_sub_ticks();
    global_clock.merge_deltas(sorted.iter().map(|w| w.clock_delta).collect::<Vec<_>>());
    let cancelled = clock::CancelToken::any_cancelled(par.cancel);
    let mut batch_elapsed = 0_u64;
    let mut stopped = false;

    let mut par_spend = Stage4ParallelSpend {
        total_spent_sub_ticks: 0,
        comp_spent_sub_ticks: 0,
        hit_global_stop: !batch.all_ran || sorted.iter().any(|w| w.stopped_by_stop_frame),
        ran_roles: true,
    };
    for w in sorted {
        par_spend.total_spent_sub_ticks = par_spend
            .total_spent_sub_ticks
            .saturating_add(w.total_spent_sub_ticks);
        par_spend.comp_spent_sub_ticks = par_spend
            .comp_spent_sub_ticks
            .saturating_add(w.comp_spent_sub_ticks);
        global_metrics.record_phase(metrics::Phase::RootHeuristics, w.root_heur_sub_ticks);
        if w.sub_mip_sub_ticks > 0 {
            global_metrics.record_phase(metrics::Phase::SubMip, w.sub_mip_sub_ticks);
        }
        if w.heur_lp_sub_ticks > 0 {
            global_metrics.record_heur_lp(w.heur_lp_sub_ticks);
        }
        targets.heur_scheduler.merge_delta(&w.heur_delta);
        targets.heur_delta.merge(&w.heur_delta);
        // A worker that ran to its end does not depend on the work limit, so its points stand as
        // long as no worker stamped before it was stopped. Later points would reach a larger
        // limit at another time stamp.
        stopped |= w.stopped_by_stop_frame;
        let w_sub_ticks = w.clock_delta.sub_ticks();
        stamp_sub_ticks = stamp_sub_ticks.saturating_add(w_sub_ticks);
        batch_elapsed = batch_elapsed.saturating_add(w_sub_ticks);
        let within_limit = global_rem.is_none_or(|rem| batch_elapsed < rem);
        if stopped || cancelled || !within_limit {
            continue;
        }
        for rec in w.candidates {
            budgets::record_verified_incumbent(targets.verified, rec.clone());
            if let Some(crushed) = commit::crush_incumbent_for_pool(par.ctx, &rec) {
                targets
                    .suite
                    .pool
                    .insert(&par.ctx.problems.kernel_model, crushed);
            }
            if budgets::is_better_incumbent(par.ctx, &rec, targets.best.as_ref()) {
                commit::announce_incumbent(
                    targets.observer,
                    par.ctx.objective.active_level,
                    &rec,
                    stamp_sub_ticks,
                );
                search::adopt_incumbent(targets.best, rec);
            }
        }
    }
    targets.suite.scheduler = targets.heur_scheduler.clone();

    par_spend
}

pub(super) struct WaveBatch<T> {
    pub(super) outputs: Vec<T>,
    pub(super) all_ran: bool,
}

/// Collects the outputs of one [`waves::run_waves`] batch, whose only cost is each worker's own.
pub(super) fn run_stage4_waves<T, F>(
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    planned_caps: &[u64],
    global_rem: Option<u64>,
    run_worker: Arc<F>,
    info: impl Fn(&T) -> (clock::WorkerId, u64, bool),
) -> Result<WaveBatch<T>, search::SearchError>
where
    T: Send + 'static,
    F: Fn(clock::WorkerId, Option<u64>) -> Result<T, search::SearchError> + Send + Sync + 'static,
{
    let mut outputs: Vec<T> = Vec::with_capacity(planned_caps.len());
    let mut wave_rem = global_rem;
    waves::run_waves(
        waves::WaveSpec {
            execution,
            cancel,
            planned_caps,
            global_rem,
            retry_first: true,
        },
        run_worker,
        &info,
        |w| {
            wave_rem = wave_rem.map(|rem| rem.saturating_sub(info(&w).1));
            outputs.push(w);
            Ok(waves::WaveStep::Continue(wave_rem))
        },
    )?;
    let all_ran = outputs.len() == planned_caps.len();

    Ok(WaveBatch { outputs, all_ran })
}

pub(super) fn delta_root_heur_spent(delta: &metrics::MetricsDelta) -> u64 {
    let heur = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootHeuristics.index())
        .copied()
        .unwrap_or(0);
    let submip = delta
        .phase_sub_ticks
        .get(metrics::Phase::SubMip.index())
        .copied()
        .unwrap_or(0);

    heur.saturating_add(submip)
}
