//! Stage execution, parallel job racing, verification, and per-job invocation for `BeforeLpGate`.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::{clock, exec};
use milp_exact::number;
use milp_heur::{self as heur, adapter, scheduler, suite};
use milp_model::kernel::{metrics, regime};
use milp_model::{ablation, policy};

use super::job;
use crate::branch::state;
use crate::node_tasks::candidates;
use crate::{self as search, clock_merge, node_tasks};

/// Remaining outer (root stage) cap after `pipeline_spent`. The root stage cap is a policy
/// constant, so this is a planning budget that never depends on the global work limit.
pub(super) fn outer_remaining(
    outer_cap_sub_ticks: Option<u64>,
    pipeline_spent: u64,
) -> Option<u64> {
    outer_cap_sub_ticks.map(|cap| cap.saturating_sub(pipeline_spent))
}

pub(super) fn clip_to_budget(cap: u64, budget: Option<u64>) -> u64 {
    budget.map_or(cap, |rem| cap.min(rem)).max(1)
}

pub(super) struct StageRunRequest<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) early_scope: super::EarlyStageScope,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) race_workers: usize,
    pub(super) stage_plan: super::PreLpStagePlan,
    pub(super) later_reserved_sub_ticks: u64,
    pub(super) seed: Option<Arc<[i64]>>,
    pub(super) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(super) outer_cap_sub_ticks: Option<u64>,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct StageRunOutput {
    pub(super) incumbent: Option<search::IncumbentRecord>,
    pub(super) seed: Option<Arc<[i64]>>,
}

/// The executor racing `workers` jobs: never wider than `execution`, and inline inside a worker of
/// another epoch.
pub(super) fn race_executor(
    execution: &exec::Execution,
    workers: usize,
) -> Result<exec::Execution, search::SearchError> {
    let count = u16::try_from(workers.max(1)).unwrap_or(u16::MAX);
    let workers = exec::WorkerCount::new(count.min(execution.workers().get()))
        .map_err(|source| search::SearchError::Exec { source })?;

    Ok(execution.sub_executor(workers))
}

/// Runs the jobs of one stage, sequentially (stopping at the first verified incumbent) or
/// concurrently (merging at a barrier in canonical job order).
pub(super) fn run_stage(
    req: StageRunRequest<'_>,
    global_clock: &mut clock::GlobalClock,
    accounting: (
        &mut scheduler::HeurScheduler,
        &mut heur::manager::HeurManager,
        &mut clock::DetClock,
        &mut scheduler::SchedulerDelta,
        &mut metrics::MetricsDelta,
        &mut u64,
    ),
) -> Result<StageRunOutput, search::SearchError> {
    let (heur_scheduler, heur_manager, gate_clk, heur_delta, delta, pipeline_spent) = accounting;
    let km = &req.ctx.problems.kernel_model;
    let jobs = req.stage_plan.stage.jobs();
    let stage_plan = req.stage_plan;
    let has_cont = km.has_continuous_columns();
    let sibling_floor =
        clock::DetClock::work_units_to_sub_ticks(adapter::SIBLING_COMPLETION_MIN_WU);
    let sibling_cap = if has_cont {
        Some(adapter::sibling_completion_cap_for_policy(
            km,
            &metrics::Metrics::new(),
            &req.mip_policy.lp_bridge,
            None,
        ))
    } else {
        None
    };
    let ablation_arc: Arc<ablation::AblationOverrides> =
        Arc::new(heur_scheduler.ablation_overrides().clone());
    let ablation_for_spec = Arc::clone(&ablation_arc);
    let job_spec_for = move |rule: heur::RuleFamily| {
        let base_budget = stage_plan.job_budget_for_index();
        let job_budget = ablation_for_spec
            .apply_to_budget(rule.component_id(), base_budget)
            .max(1);
        let completion_headroom =
            sibling_cap.map_or(0, |cap| cap.min(job_budget.max(sibling_floor)));
        job::JobSpec {
            stage: stage_plan.stage,
            budget_sub_ticks: job_budget,
            frame_sub_ticks: job_budget.saturating_add(completion_headroom),
        }
    };
    let mut out = StageRunOutput {
        incumbent: None,
        seed: None,
    };

    // Every job's budget frame is fixed at stage start from the stage plan and the stage's
    // allocation of the remaining outer pipeline cap, so sequential execution never under-sizes
    // early stages against late fallback limits while `total_cap_sub_ticks` strictly bounds total
    // pipeline spend. Neither input depends on the global work limit: that limit only enters as a
    // stop frame (invisible to every planning decision inside the job) and as the post-job check
    // below, so what a job does before the limit is identical under any larger limit.
    let stage_outer_rem = outer_remaining(req.outer_cap_sub_ticks, *pipeline_spent).map(|rem| {
        let rem_limits = stage_plan
            .limit_sub_ticks
            .saturating_add(req.later_reserved_sub_ticks);
        if rem >= rem_limits {
            rem.saturating_sub(req.later_reserved_sub_ticks)
        } else {
            u64::try_from(
                u128::from(rem).saturating_mul(u128::from(stage_plan.limit_sub_ticks))
                    / u128::from(rem_limits.max(1)),
            )
            .unwrap_or(rem)
            .max(1)
        }
    });
    let ablation_for_cap = Arc::clone(&ablation_arc);
    let frame_cap_for = move |job_spec: job::JobSpec, rule: heur::RuleFamily| {
        let (num, den) = stage_plan.job_weight_fraction();
        let share = stage_outer_rem.map(|rem| {
            let base_share = (rem.saturating_mul(num) / den).max(1);
            ablation_for_cap
                .apply_to_budget(rule.component_id(), base_share)
                .max(1)
        });
        clip_to_budget(job_spec.frame_sub_ticks, share)
    };

    let granted = race_executor(req.execution, req.race_workers)?.workers();
    if granted == exec::WorkerCount::ONE || jobs.len() <= 1 {
        for (job_index, &rule) in jobs.iter().enumerate() {
            if clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }
            let view = gate_clk.view();
            if !req.early_scope.admits(rule)
                || !heur_scheduler.is_rule_enabled(rule)
                || !heur_manager.can_run(rule, &view)
            {
                continue;
            }
            heur_manager.begin_call(rule, &view);
            let job_spec = job_spec_for(rule);
            let job_out = run_pre_lp_job(job::JobRequest {
                job_index,
                spec: job_spec,
                frame_cap_sub_ticks: frame_cap_for(job_spec, rule),
                stop_sub_ticks: search::remaining_work_sub_ticks(req.mip_policy, global_clock),
                km,
                structure: &req.ctx.problems.structure,
                active_slot: req.ctx.objective.active_slot,
                mip_policy: req.mip_policy,
                ablation: heur_scheduler.ablation_overrides(),
                root_prop: req.root_prop,
                seed: req.seed.as_deref(),
                cancel: req.cancel,
            })?;
            let job_spent = job_out.spent_sub_ticks;
            let candidates = job::absorb_job(
                job_out,
                req.seed.as_deref(),
                (heur_scheduler, heur_delta, delta, pipeline_spent),
                &mut out.seed,
                global_clock,
            );
            gate_clk.charge_sub_ticks(job_spent);
            if limit_reached(&req, global_clock) {
                heur_manager.finish_call(rule, job_spent, false, &gate_clk.view());
                break;
            }
            out.incumbent = verify_first(&req, candidates, delta, global_clock);
            heur_manager.finish_call(rule, job_spent, out.incumbent.is_some(), &gate_clk.view());
            if out.incumbent.is_some() {
                break;
            }
        }
        return Ok(out);
    }

    let eligible_indices: Vec<usize> = {
        let stage_view = gate_clk.view();
        jobs.iter()
            .enumerate()
            .filter_map(|(idx, &rule)| {
                (req.early_scope.admits(rule)
                    && heur_scheduler.is_rule_enabled(rule)
                    && heur_manager.can_run(rule, &stage_view))
                .then_some(idx)
            })
            .collect()
    };
    if eligible_indices.is_empty() {
        return Ok(out);
    }

    let race_exec = race_executor(req.execution, req.race_workers.min(eligible_indices.len()))?;
    // Each worker strides over the jobs, so the stride is the count the executor granted.
    let workers = usize::from(race_exec.workers().get());
    let (km_arc, struct_arc, active_slot, policy_copy) = (
        Arc::clone(km),
        Arc::clone(&req.ctx.problems.structure),
        req.ctx.objective.active_slot,
        *req.mip_policy,
    );
    let (cancel_owned, seed_arc, root_prop_arc) = (
        req.cancel.cloned(),
        req.seed.clone(),
        req.root_prop.cloned(),
    );
    let stop_sub_ticks = search::remaining_work_sub_ticks(req.mip_policy, global_clock);
    let eligible_arc = Arc::new(eligible_indices);
    let raw_res = race_exec.execute_epoch(race_exec.next_solve_id(), req.cancel, move |wid| {
        let mut outs = Vec::new();
        let mut worker_spent = 0_u64;
        for &job_index in eligible_arc.iter().skip(wid.index()).step_by(workers) {
            let Some(&rule) = jobs.get(job_index) else {
                continue;
            };
            let job_stop = stop_sub_ticks.map(|rem| rem.saturating_sub(worker_spent));
            if job_stop == Some(0) {
                break;
            }
            let job_spec = job_spec_for(rule);
            let job_out = run_pre_lp_job(job::JobRequest {
                job_index,
                spec: job_spec,
                frame_cap_sub_ticks: frame_cap_for(job_spec, rule),
                stop_sub_ticks: job_stop,
                km: &km_arc,
                structure: &struct_arc,
                active_slot,
                mip_policy: &policy_copy,
                ablation: &ablation_arc,
                root_prop: root_prop_arc.as_ref(),
                seed: seed_arc.as_deref(),
                cancel: cancel_owned.as_ref(),
            })?;
            worker_spent = worker_spent.saturating_add(job_out.spent_sub_ticks);
            outs.push(job_out);
        }
        Ok::<_, search::SearchError>(outs)
    });
    let mut job_outs: Vec<job::JobOutput> = match raw_res {
        Ok(list) => {
            let mut flat = Vec::new();
            for worker_outs in list {
                flat.extend(worker_outs?);
            }
            flat
        }
        Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
        Err(source) => return Err(search::SearchError::Exec { source }),
    };
    job_outs.sort_by_key(|j| j.job_index);

    // Absorb and verify in canonical job order exactly as the sequential schedule would, so a
    // candidate is checked at the same cumulative work (and against the same global limit) as
    // there. Every job's work is charged, but once the cumulative work reaches the global limit
    // no later candidate is verified: it was discovered past the limit.
    let mut past_limit = false;
    for job_out in job_outs {
        let rule = jobs.get(job_out.job_index).copied();
        let job_spent = job_out.spent_sub_ticks;
        if let Some(r) = rule {
            heur_manager.begin_call(r, &gate_clk.view());
        }
        let candidates = job::absorb_job(
            job_out,
            req.seed.as_deref(),
            (heur_scheduler, heur_delta, delta, pipeline_spent),
            &mut out.seed,
            global_clock,
        );
        gate_clk.charge_sub_ticks(job_spent);
        if out.incumbent.is_some() || past_limit {
            if let Some(r) = rule {
                heur_manager.finish_call(r, job_spent, false, &gate_clk.view());
            }
            continue;
        }
        if limit_reached(&req, global_clock) {
            past_limit = true;
            if let Some(r) = rule {
                heur_manager.finish_call(r, job_spent, false, &gate_clk.view());
            }
            continue;
        }
        out.incumbent = verify_first(&req, candidates, delta, global_clock);
        if let Some(r) = rule {
            heur_manager.finish_call(r, job_spent, out.incumbent.is_some(), &gate_clk.view());
        }
    }

    Ok(out)
}

/// Returns `true` once the cumulative work has reached the global work limit (or the solve
/// was cancelled): candidates absorbed from that point on were discovered past the limit and
/// are never verified or emitted, and the pipeline stops.
fn limit_reached(req: &StageRunRequest<'_>, global_clock: &clock::GlobalClock) -> bool {
    !search::check_budget(req.mip_policy, global_clock, req.cancel).is_continue()
}

/// Verifies `candidates` in order against the original model and returns the first accepted.
fn verify_first(
    req: &StageRunRequest<'_>,
    candidates: Vec<heur::PrimalCandidate>,
    delta: &mut metrics::MetricsDelta,
    global_clock: &mut clock::GlobalClock,
) -> Option<search::IncumbentRecord> {
    if candidates.is_empty() {
        return None;
    }
    let mut eval_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        req.mip_policy.execution.family_weights(),
    );
    let mut host = FirstVerified {
        req,
        delta,
        global_clock,
        found: None,
    };
    candidates::verify_candidates_bounded(&mut eval_clk, candidates, req.cancel, &mut host);

    host.found
}

// Keeps the first verified record and stops there.
struct FirstVerified<'a> {
    req: &'a StageRunRequest<'a>,
    delta: &'a mut metrics::MetricsDelta,
    global_clock: &'a mut clock::GlobalClock,
    found: Option<search::IncumbentRecord>,
}

impl candidates::VerifyHost for FirstVerified<'_> {
    fn remaining(&self, _clk: &clock::DetClock) -> Option<u64> {
        search::remaining_work_sub_ticks(self.req.mip_policy, self.global_clock)
    }

    fn input(&self) -> node_tasks::HeurEvalInput<'_> {
        node_tasks::HeurEvalInput {
            ctx: self.req.ctx,
            mip_policy: self.req.mip_policy,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: self.req.exact_held,
            found_at_node: 0,
            found_work_sub_ticks: self.global_clock.level_sub_ticks(),
            discovery: search::Discovery::new(
                heur::ExecutionStage::PreLp,
                metrics::Phase::RootHeuristics,
                self.global_clock.cumulative_sub_ticks(),
            ),
            cancel: self.req.cancel,
        }
    }

    fn charge(&mut self, clk: &mut clock::DetClock) {
        clock_merge::charge_phase(
            clk,
            self.global_clock,
            self.delta,
            metrics::Phase::RootHeuristics,
        );
    }

    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()> {
        self.found = Some(record);
        ControlFlow::Break(())
    }
}

/// Runs one stage job (a single rule family) in a fresh suite on its own clock.
pub(super) fn run_pre_lp_job(
    req: job::JobRequest<'_>,
) -> Result<job::JobOutput, search::SearchError> {
    let mip_policy = req.mip_policy;
    let rule_slice = req
        .spec
        .stage
        .jobs()
        .get(req.job_index..=req.job_index)
        .unwrap_or(&[]);
    let worker = clock::WorkerId::new(u16::try_from(req.job_index).unwrap_or(u16::MAX));
    let mut clk = clock::DetClock::new(worker, mip_policy.execution.family_weights());
    let t0 = clk.spent_sub_ticks();
    let mut suite_driver = Box::new(suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge));
    suite_driver.set_ablation_overrides(req.ablation.clone());
    suite_driver.set_shared_model(Some(Arc::clone(req.km)));
    suite_driver.set_root_propagation(req.root_prop.cloned());
    suite_driver.set_pre_lp_seed(req.seed.map(<[i64]>::to_vec));
    let m_snap = metrics::Metrics::new();
    let mut frame = clk.push_bounded_frame_sub_ticks(req.frame_cap_sub_ticks, req.stop_sub_ticks);
    let sub_solver = crate::sub_solve::SUB_SOLVER.with_ablation(req.ablation);
    let stage_req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::PreLp,
        model: req.km,
        active_slot: req.active_slot,
        relaxation: None,
        structure: Some(req.structure),
        regime: regime::SearchRegime::default(),
        metrics: &m_snap,
        stage_budget_sub_ticks: Some(req.spec.budget_sub_ticks),
        cancel: req.cancel,
        selected_rules: Some(rule_slice),
        sub_presolver: None,
        sub_solver: Some(&sub_solver),
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let _ = frame.finish();
    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let sw = suite_driver.last_stage_work();
    Ok(job::JobOutput {
        job_index: req.job_index,
        candidates,
        heur_delta: suite_driver.take_last_delta(),
        spent_sub_ticks: spent,
        sub_mip_sub_ticks: sw.sub_mip_sub_ticks.min(spent),
        heur_lp_sub_ticks: sw.heur_lp_sub_ticks,
        clock_delta: clk.take_delta(),
        seed: suite_driver.take_pre_lp_seed(),
    })
}
