//! Pre-LP primal pipeline (`BeforeLpGate`) run before the root LP while no incumbent exists.
//!
//! The gate first propagates the root domains to collect implied integer fixings (and to
//! detect infeasibility), then runs a fixed canonical sequence of primal stages:
//!
//! 1. [`PreLpStage::BoxRepair`]: cheap box/lock rounding points followed by one-opt
//!    interval repair;
//! 2. [`PreLpStage::FixPropagate`]: fix-and-propagate along several priority orders (with
//!    a partial-fixing sub-MIP) and implication-graph constructive fixing, each order
//!    drawing at most one priced fixing pass from the job budget;
//! 3. [`PreLpStage::Constructive`]: rapid clique/cover depth-first search, set-cover
//!    construction, and shift-and-propagate;
//! 4. [`PreLpStage::WalkRepair`]: weighted-violation jump/walk local search.
//!
//! The sequential phase stops at the first verified incumbent. Every stage owns its own
//! size-relative limit ([`policy::PreLpStageLimit`], affine in nonzeros and integer
//! columns), and [`policy::BeforeLpGatePolicy::total_work_cap`] bounds the combined pre-LP
//! pipeline in deterministic model-local work units. Whenever the unscaled early stages
//! (root propagation, box repair, fix-and-propagate, and constructive search) exceed `66%`
//! of that ceiling, they scale proportionally into that `66%` share (bounded above by each
//! stage's own model-local limit) while keeping root propagation within `1/8` of it;
//! execution reserves the remaining `34%` floor for [`PreLpStage::WalkRepair`] (passing any
//! unused early slack forward) so neither early stages nor the root LP are starved on large-nonzero models. Each stage distributes its limit
//! evenly across its jobs and charges honestly to the deterministic clock; the optional root
//! stage cap (a policy constant) combines with the model-local ceiling to bound the whole
//! pre-LP pipeline without shaping by remaining global work. The global work limit never
//! sizes a stage or a job: it only acts as a stop frame around each job (invisible to the
//! job's planning, see `clock::DetClock::push_stop_frame_sub_ticks`) and as a check after
//! each job in canonical order. Everything the pipeline emits before the limit is therefore
//! identical under any larger limit (strict prefix determinism).
//!
//! With several workers, the jobs of one stage run concurrently from the same stage-start
//! seed, merge at a barrier in canonical job order, and the global clock advances by the
//! sum of all worker deltas, so no worker effort is discarded. Every job receives the same
//! budget, frame cap (fixed at stage start from an even split of the hard limit), and inputs
//! as in the sequential schedule, and its clock (hence its random streams) is keyed by the
//! canonical job index rather than the executing thread. Verification walks jobs in the same
//! canonical order, so one and many workers accept the same incumbent.
//!
//! Stage design follows Berthold (2014), *Primal Heuristics in Mixed Integer Programming*,
//! Springer, and Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin.

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem};
use milp_exact::number;

use crate::branch::state;
use crate::heur::{self, scheduler, suite};
use crate::kernel::{metrics, propagation, regime, structure, trail};
use crate::policy;
use crate::search::{self, node_tasks};

/// Share of [`policy::BeforeLpGatePolicy::total_work_cap`] available to the combined early
/// stages (root propagation, box repair, fix-and-propagate, and constructive search); the
/// remaining `34%` is reserved as a guaranteed floor for [`PreLpStage::WalkRepair`].
const EARLY_CAP_PERCENT: u64 = 66;

const fn early_stage_cap_sub_ticks(total_cap_sub_ticks: u64) -> u64 {
    let scaled = total_cap_sub_ticks.saturating_mul(EARLY_CAP_PERCENT) / 100;
    if scaled > 0 { scaled } else { 1 }
}

/// Canonical pre-LP primal stages, executed in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PreLpStage {
    /// Box/lock rounding points with one-opt interval repair.
    BoxRepair,
    /// Fix-and-propagate along priority orders plus implication-graph fixing.
    FixPropagate,
    /// Rapid clique/cover search, set-cover construction, and shift-and-propagate.
    Constructive,
    /// Weighted-violation jump/walk repair.
    WalkRepair,
}

impl PreLpStage {
    /// Every stage in canonical execution order.
    pub(crate) const CANONICAL: [Self; 4] = [
        Self::BoxRepair,
        Self::FixPropagate,
        Self::Constructive,
        Self::WalkRepair,
    ];

    /// Jobs (one rule family each) of this stage in canonical job order.
    pub(crate) const fn jobs(self) -> &'static [heur::RuleFamily] {
        match self {
            Self::BoxRepair => &[heur::RuleFamily::Rounding, heur::RuleFamily::IntervalSweep],
            Self::FixPropagate => &[heur::RuleFamily::LockFixing, heur::RuleFamily::DepGraph],
            Self::Constructive => &[
                heur::RuleFamily::RapidClique,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::Shift,
            ],
            Self::WalkRepair => &[heur::RuleFamily::FeasibilityJump],
        }
    }

    const fn limit(self, gate_policy: &policy::BeforeLpGatePolicy) -> policy::PreLpStageLimit {
        match self {
            Self::BoxRepair => gate_policy.box_repair,
            Self::FixPropagate => gate_policy.fix_propagate,
            Self::Constructive => gate_policy.constructive,
            Self::WalkRepair => gate_policy.walk_repair,
        }
    }
    /// Weight of this early stage when proportional clipping to `early_stages_cap` engages.
    ///
    /// Prioritizes fast O(nnz) rounding/repair over expensive constructive search so compact
    /// pre-LP caps do not starve cheap rounding hits.
    const fn early_clip_weight(self) -> u64 {
        match self {
            Self::BoxRepair => 10,
            Self::FixPropagate => 7,
            Self::Constructive => 7,
            Self::WalkRepair => 1,
        }
    }
}

/// Size-relative work limit assigned to one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreLpStagePlan {
    pub(crate) stage: PreLpStage,
    pub(crate) limit_sub_ticks: u64,
}

impl PreLpStagePlan {
    /// Equal per-job share of the stage limit.
    #[cfg(test)]
    pub(crate) fn job_budget_sub_ticks(self) -> u64 {
        let jobs = u64::try_from(self.stage.jobs().len()).unwrap_or(1).max(1);

        (self.limit_sub_ticks / jobs).max(1)
    }

    /// Fractional `(numerator, denominator)` share of the stage budget for `job_index`.
    pub(crate) fn job_weight_fraction(self, _job_index: usize) -> (u64, u64) {
        let jobs = self.stage.jobs().len();
        (1, u64::try_from(jobs).unwrap_or(1).max(1))
    }

    /// Job-specific share of the stage limit using [`Self::job_weight_fraction`].
    pub(crate) fn job_budget_for_index(self, job_index: usize) -> u64 {
        let (num, den) = self.job_weight_fraction(job_index);
        (self.limit_sub_ticks.saturating_mul(num) / den).max(1)
    }
}

/// Complete pre-LP schedule computed by [`BeforeLpGate::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreLpPlan {
    pub(crate) propagation_sub_ticks: u64,
    pub(crate) total_cap_sub_ticks: u64,
    pub(crate) stages: [PreLpStagePlan; 4],
    pub(crate) race_workers: usize,
}

/// Decision returned by [`BeforeLpGate::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateDecision {
    /// Skip the pre-LP pipeline (disabled, no integer columns, or incumbent present).
    Skip,
    /// Execute propagation and the staged primal pipeline under the given plan.
    Run(PreLpPlan),
}

/// Output accumulated from [`BeforeLpGate::execute`].
pub(crate) struct BeforeLpOutcome {
    pub(crate) best_candidate: Option<search::IncumbentRecord>,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    pub(crate) delta: metrics::MetricsDelta,
    pub(crate) implied_fixings: Vec<(problem::column::Id, bool, i64)>,
    pub(crate) proved_infeasible: bool,
    pub(crate) pre_lp_seed: Option<Vec<i64>>,
}

impl BeforeLpOutcome {
    fn empty(
        heur_delta: scheduler::SchedulerDelta,
        delta: metrics::MetricsDelta,
        implied_fixings: Vec<(problem::column::Id, bool, i64)>,
    ) -> Self {
        Self {
            best_candidate: None,
            heur_delta,
            delta,
            implied_fixings,
            proved_infeasible: false,
            pre_lp_seed: None,
        }
    }
}

/// Bundled inputs executing [`BeforeLpGate::execute`] cleanly.
pub(crate) struct BeforeLpExecRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) decision: GateDecision,
    pub(crate) exact_held: &'a [number::Rational],
    /// Optional root stage cap bounding the whole pre-LP block (an outer limit frame).
    pub(crate) outer_cap_sub_ticks: Option<u64>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Deterministic controller deciding and executing the pre-LP primal pipeline.
pub(crate) struct BeforeLpGate;

impl BeforeLpGate {
    /// Decides whether the pre-LP pipeline runs and sizes each stage from the model size.
    pub(crate) fn decide(
        gate_policy: &policy::BeforeLpGatePolicy,
        heur_policy: &policy::HeurPolicy,
        km: &crate::kernel::model::Model,
        has_incumbent: bool,
        available_workers: usize,
    ) -> GateDecision {
        if heur_policy.enabled.is_off() || gate_policy.enabled.is_off() {
            return GateDecision::Skip;
        }
        if gate_policy.skip_when_incumbent_present.is_on() && has_incumbent {
            return GateDecision::Skip;
        }
        // Exact integer count (not the per-mille density, which rounds a handful of integer
        // columns in a large continuous model down to zero).
        let integers = u64::try_from(km.num_integer_cols()).unwrap_or(u64::MAX);
        if integers == 0 {
            return GateDecision::Skip;
        }

        let nnz = u64::try_from(km.total_nnz()).unwrap_or(u64::MAX);
        let raw_prop = gate_policy.propagation.sub_ticks(nnz, integers).max(1);
        let raw_stage_sum = PreLpStage::CANONICAL
            .iter()
            .map(|stage| stage.limit(gate_policy).sub_ticks(nnz, integers).max(1))
            .fold(0_u64, u64::saturating_add);
        let policy_cap_sub_ticks = gate_policy.total_work_cap.sub_ticks().max(1);
        let early_cap_sub_ticks = early_stage_cap_sub_ticks(policy_cap_sub_ticks);
        let early_stages = [
            PreLpStage::BoxRepair,
            PreLpStage::FixPropagate,
            PreLpStage::Constructive,
        ];
        let raw_weighted_early_sum = early_stages
            .into_iter()
            .map(|s| {
                s.limit(gate_policy)
                    .sub_ticks(nnz, integers)
                    .max(1)
                    .saturating_mul(s.early_clip_weight())
            })
            .fold(0_u64, u64::saturating_add);
        let raw_early_stages = early_stages
            .into_iter()
            .map(|s| s.limit(gate_policy).sub_ticks(nnz, integers).max(1))
            .fold(0_u64, u64::saturating_add);
        let raw_early_sum = raw_prop.saturating_add(raw_early_stages);
        let raw_walk = PreLpStage::WalkRepair
            .limit(gate_policy)
            .sub_ticks(nnz, integers)
            .max(1);
        let raw_sum = raw_prop.saturating_add(raw_stage_sum);
        let headroom_allowance = if km.has_continuous_columns() {
            clock::DetClock::work_units_to_sub_ticks(suite::SIBLING_COMPLETION_MIN_WU)
                .saturating_mul(2)
        } else {
            0
        };
        let total_cap_sub_ticks = raw_sum
            .saturating_add(headroom_allowance)
            .min(policy_cap_sub_ticks)
            .max(1);
        let propagation_sub_ticks = if raw_early_sum <= early_cap_sub_ticks {
            raw_prop
        } else {
            raw_prop.min((early_cap_sub_ticks / 8).max(1))
        };
        let early_stages_cap = early_cap_sub_ticks
            .saturating_sub(propagation_sub_ticks)
            .max(1);
        let stages = PreLpStage::CANONICAL.map(|stage| {
            let raw = stage.limit(gate_policy).sub_ticks(nnz, integers).max(1);
            let limit_sub_ticks = match stage {
                PreLpStage::WalkRepair => raw_walk.min(policy_cap_sub_ticks).max(1),
                PreLpStage::BoxRepair | PreLpStage::FixPropagate | PreLpStage::Constructive => {
                    if raw_early_sum <= early_cap_sub_ticks {
                        raw
                    } else {
                        u64::try_from(
                            u128::from(raw.saturating_mul(stage.early_clip_weight()))
                                .saturating_mul(u128::from(early_stages_cap))
                                / u128::from(raw_weighted_early_sum.max(1)),
                        )
                        .unwrap_or(1)
                        .min(raw)
                        .max(1)
                    }
                }
            };
            PreLpStagePlan {
                stage,
                limit_sub_ticks,
            }
        });
        let race_workers = available_workers
            .min(usize::from(gate_policy.max_race_workers.get()))
            .max(1);

        GateDecision::Run(PreLpPlan {
            propagation_sub_ticks,
            total_cap_sub_ticks,
            stages,
            race_workers,
        })
    }

    /// Executes propagation and the canonical stage sequence until the first incumbent.
    pub(crate) fn execute(
        req: BeforeLpExecRequest<'_>,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<BeforeLpOutcome, search::SearchError> {
        let mip_policy = req.mip_policy;
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut delta = metrics::MetricsDelta::new();
        let km = &req.ctx.problems.kernel_model;
        let structure = &req.ctx.problems.structure;
        let cancel = req.cancel;
        let GateDecision::Run(plan) = req.decision else {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, Vec::new()));
        };
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, Vec::new()));
        }

        let mut main_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let t0 = main_clk.spent_sub_ticks();
        let mut root_trail = trail::Trail::from_model(km);
        let mut prop = propagation::Propagation::new(Arc::clone(km));
        main_clk.record(
            clock::CounterFamily::Scan,
            prop.setup_ops()
                .saturating_add(heur::verify::trail_setup_ops(km, None)),
        );
        let effective_outer_cap = Some(
            req.outer_cap_sub_ticks
                .map_or(plan.total_cap_sub_ticks, |cap| {
                    cap.min(plan.total_cap_sub_ticks)
                }),
        );
        let prop_cap = clip_to_budget(
            plan.propagation_sub_ticks,
            outer_remaining(effective_outer_cap, main_clk.spent_sub_ticks()),
        );
        let (prop_res, implied_fixings) = {
            let mut frame = main_clk.push_bounded_frame_sub_ticks(
                prop_cap,
                search::remaining_work_sub_ticks(mip_policy, global_clock),
            );
            let out = prop.propagate(
                &mut root_trail,
                structure,
                req.ctx.objective.active_level,
                None,
                frame.clock_mut(),
            );
            let _ = frame.finish();
            let mut fixings = Vec::new();
            if !matches!(out, propagation::PropagateOutcome::Conflict { .. }) {
                let entries = root_trail.entries();
                main_clk.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(entries.len()).unwrap_or(u64::MAX),
                );
                for entry in entries {
                    if let Some(col_spec) = km.columns().get(entry.column.slot())
                        && col_spec.integrality == problem::column::Integrality::Integer
                    {
                        let is_lower = matches!(entry.side, domain::Side::Lower);
                        fixings.push((entry.column, is_lower, entry.applied));
                    }
                }
            }
            delta.record_phase_elapsed(metrics::Phase::PropagationConflict, t0, &main_clk);
            (out, fixings)
        };
        let mut pipeline_spent = main_clk.spent_sub_ticks();
        global_clock.merge_deltas([main_clk.take_delta()]);
        if matches!(prop_res, propagation::PropagateOutcome::Conflict { .. }) {
            return Ok(BeforeLpOutcome {
                proved_infeasible: true,
                ..BeforeLpOutcome::empty(heur_delta, delta, Vec::new())
            });
        }

        if mip_policy.heur.enabled.is_off() {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, implied_fixings));
        }

        let mut seed: Option<Arc<[i64]>> = None;
        let walk_floor_sub_ticks = plan
            .total_cap_sub_ticks
            .saturating_sub(early_stage_cap_sub_ticks(plan.total_cap_sub_ticks));
        for (stage_idx, stage_plan) in plan.stages.into_iter().enumerate() {
            if let clock::CheckOutcome::Stop(_) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                break;
            }
            if outer_remaining(effective_outer_cap, pipeline_spent) == Some(0) {
                break;
            }
            let later_reserved_sub_ticks =
                plan.stages
                    .get(stage_idx.saturating_add(1)..)
                    .map_or(0, |rest| {
                        rest.iter()
                            .map(|s| match s.stage {
                                PreLpStage::WalkRepair => {
                                    s.limit_sub_ticks.min(walk_floor_sub_ticks)
                                }
                                _ => s.limit_sub_ticks,
                            })
                            .fold(0_u64, u64::saturating_add)
                    });
            let stage_req = StageRunRequest {
                ctx: req.ctx,
                mip_policy,
                execution: req.execution,
                plan: &plan,
                stage_plan,
                later_reserved_sub_ticks,
                seed: seed.clone(),
                outer_cap_sub_ticks: effective_outer_cap,
                exact_held: req.exact_held,
                cancel,
            };
            let stage_out = run_stage(
                stage_req,
                global_clock,
                (
                    &mut heur_scheduler,
                    &mut heur_delta,
                    &mut delta,
                    &mut pipeline_spent,
                ),
            )?;
            if stage_out.seed.is_some() {
                seed = stage_out.seed;
            }
            if let Some(best) = stage_out.incumbent {
                return Ok(BeforeLpOutcome {
                    best_candidate: Some(best),
                    ..BeforeLpOutcome::empty(heur_delta, delta, implied_fixings)
                });
            }
        }

        Ok(BeforeLpOutcome {
            pre_lp_seed: seed.map(|s| s.to_vec()),
            ..BeforeLpOutcome::empty(heur_delta, delta, implied_fixings)
        })
    }
}

/// Remaining outer (root stage) cap after `pipeline_spent`. The root stage cap is a policy
/// constant, so this is a planning budget that never depends on the global work limit.
fn outer_remaining(outer_cap_sub_ticks: Option<u64>, pipeline_spent: u64) -> Option<u64> {
    outer_cap_sub_ticks.map(|cap| cap.saturating_sub(pipeline_spent))
}

fn clip_to_budget(cap: u64, budget: Option<u64>) -> u64 {
    budget.map_or(cap, |rem| cap.min(rem)).max(1)
}

struct StageRunRequest<'a> {
    ctx: &'a Arc<state::LevelContext>,
    mip_policy: &'a policy::MipPolicy,
    execution: &'a exec::Execution,
    plan: &'a PreLpPlan,
    stage_plan: PreLpStagePlan,
    later_reserved_sub_ticks: u64,
    seed: Option<Arc<[i64]>>,
    outer_cap_sub_ticks: Option<u64>,
    exact_held: &'a [number::Rational],
    cancel: Option<&'a clock::CancelToken>,
}

struct StageRunOutput {
    incumbent: Option<search::IncumbentRecord>,
    seed: Option<Arc<[i64]>>,
}

/// Runs the jobs of one stage, sequentially (stopping at the first verified incumbent) or
/// concurrently (merging at a barrier in canonical job order).
fn run_stage(
    req: StageRunRequest<'_>,
    global_clock: &mut clock::GlobalClock,
    accounting: (
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut metrics::MetricsDelta,
        &mut u64,
    ),
) -> Result<StageRunOutput, search::SearchError> {
    let (heur_scheduler, heur_delta, delta, pipeline_spent) = accounting;
    let km = &req.ctx.problems.kernel_model;
    let jobs = req.stage_plan.stage.jobs();
    let stage_plan = req.stage_plan;
    let has_cont = km.has_continuous_columns();
    let sibling_floor = clock::DetClock::work_units_to_sub_ticks(suite::SIBLING_COMPLETION_MIN_WU);
    let sibling_cap = if has_cont {
        Some(suite::sibling_completion_cap_for_policy(
            km,
            &metrics::Metrics::new(),
            &req.mip_policy.lp_bridge,
            None,
        ))
    } else {
        None
    };
    let job_spec_for = move |job_index: usize| {
        let job_budget = stage_plan.job_budget_for_index(job_index);
        let completion_headroom =
            sibling_cap.map_or(0, |cap| cap.min(job_budget.max(sibling_floor)));
        JobSpec {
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
    let frame_cap_for = move |job_spec: JobSpec, job_index: usize| {
        let (num, den) = stage_plan.job_weight_fraction(job_index);
        let share = stage_outer_rem.map(|rem| (rem.saturating_mul(num) / den).max(1));
        clip_to_budget(job_spec.frame_sub_ticks, share)
    };

    if req.plan.race_workers <= 1 || jobs.len() <= 1 {
        for job_index in 0..jobs.len() {
            if clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }
            let job_spec = job_spec_for(job_index);
            let job_out = run_pre_lp_job(JobRequest {
                job_index,
                spec: job_spec,
                frame_cap_sub_ticks: frame_cap_for(job_spec, job_index),
                stop_sub_ticks: search::remaining_work_sub_ticks(req.mip_policy, global_clock),
                km,
                structure: &req.ctx.problems.structure,
                active_slot: req.ctx.objective.active_slot,
                mip_policy: req.mip_policy,
                seed: req.seed.as_deref(),
                cancel: req.cancel,
            })?;
            let candidates = absorb_job(
                job_out,
                req.seed.as_deref(),
                (heur_scheduler, heur_delta, delta, pipeline_spent),
                &mut out.seed,
                global_clock,
            );
            if limit_reached(&req, global_clock) {
                break;
            }
            out.incumbent = verify_first(&req, candidates, delta, global_clock);
            if out.incumbent.is_some() {
                break;
            }
        }
        return Ok(out);
    }

    let workers = req.plan.race_workers.min(jobs.len()).max(1);
    let wcount = exec::WorkerCount::new(u16::try_from(workers).unwrap_or(1))
        .map_err(|source| search::SearchError::Exec { source })?;
    let race_exec = match req.execution {
        exec::Execution::Pool { pool, .. } => exec::Execution::Pool {
            pool: pool.clone(),
            workers: wcount,
        },
        _ => exec::Execution::Dedicated(wcount),
    };
    let km_arc = Arc::clone(km);
    let struct_arc = Arc::clone(&req.ctx.problems.structure);
    let active_slot = req.ctx.objective.active_slot;
    let policy_copy = *req.mip_policy;
    let cancel_owned = req.cancel.cloned();
    let seed_arc = req.seed.clone();
    let job_count = jobs.len();
    let stop_sub_ticks = search::remaining_work_sub_ticks(req.mip_policy, global_clock);
    let raw_res = race_exec.execute_epoch(exec::SolveId::new(1), req.cancel, move |wid| {
        let mut outs = Vec::new();
        let mut worker_spent = 0_u64;
        for job_index in (wid.index()..job_count).step_by(workers) {
            let job_stop = stop_sub_ticks.map(|rem| rem.saturating_sub(worker_spent));
            if job_stop == Some(0) {
                break;
            }
            let job_spec = job_spec_for(job_index);
            let job_out = run_pre_lp_job(JobRequest {
                job_index,
                spec: job_spec,
                frame_cap_sub_ticks: frame_cap_for(job_spec, job_index),
                stop_sub_ticks: job_stop,
                km: &km_arc,
                structure: &struct_arc,
                active_slot,
                mip_policy: &policy_copy,
                seed: seed_arc.as_deref(),
                cancel: cancel_owned.as_ref(),
            })?;
            worker_spent = worker_spent.saturating_add(job_out.spent_sub_ticks);
            outs.push(job_out);
        }
        Ok::<_, search::SearchError>(outs)
    });
    let mut job_outs: Vec<JobOutput> = match raw_res {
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
        let candidates = absorb_job(
            job_out,
            req.seed.as_deref(),
            (heur_scheduler, heur_delta, delta, pipeline_spent),
            &mut out.seed,
            global_clock,
        );
        if out.incumbent.is_some() || past_limit {
            continue;
        }
        if limit_reached(&req, global_clock) {
            past_limit = true;
            continue;
        }
        out.incumbent = verify_first(&req, candidates, delta, global_clock);
    }

    Ok(out)
}

/// Returns `true` once the cumulative work has reached the global work limit (or the solve
/// was cancelled): candidates absorbed from that point on were discovered past the limit and
/// are never verified or emitted, and the pipeline stops.
fn limit_reached(req: &StageRunRequest<'_>, global_clock: &clock::GlobalClock) -> bool {
    !search::check_budget(req.mip_policy, global_clock, req.cancel).is_continue()
}

/// Charges one finished job to the scheduler, metrics, global clock, and pipeline total, keeps
/// the first new seed in canonical job order, and returns its candidates ranked by objective.
fn absorb_job(
    job_out: JobOutput,
    stage_seed: Option<&[i64]>,
    accounting: (
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut metrics::MetricsDelta,
        &mut u64,
    ),
    stage_out_seed: &mut Option<Arc<[i64]>>,
    global_clock: &mut clock::GlobalClock,
) -> Vec<heur::PrimalCandidate> {
    let (heur_scheduler, heur_delta, delta, pipeline_spent) = accounting;
    global_clock.merge_deltas([job_out.clock_delta]);
    *pipeline_spent = pipeline_spent.saturating_add(job_out.spent_sub_ticks);
    let sub_mip = job_out.sub_mip_sub_ticks.min(job_out.spent_sub_ticks);
    delta.add_phase_sub_ticks(
        metrics::Phase::RootHeuristics,
        job_out.spent_sub_ticks.saturating_sub(sub_mip),
    );
    if sub_mip > 0 {
        delta.add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip);
    }
    delta.heur_lp_sub_ticks = delta
        .heur_lp_sub_ticks
        .saturating_add(job_out.heur_lp_sub_ticks);
    heur_scheduler.merge_delta(&job_out.heur_delta);
    heur_delta.merge(&job_out.heur_delta);
    if stage_out_seed.is_none()
        && let Some(new_seed) = job_out.seed
        && stage_seed != Some(new_seed.as_slice())
    {
        *stage_out_seed = Some(Arc::from(new_seed));
    }
    let mut candidates = job_out.candidates;
    candidates.sort_by(|a, b| {
        a.objective.cmp(&b.objective).then_with(|| {
            a.rule
                .map(heur::RuleFamily::index)
                .cmp(&b.rule.map(heur::RuleFamily::index))
        })
    });

    candidates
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
    for cand in candidates {
        let rem = search::remaining_work_sub_ticks(req.mip_policy, global_clock);
        if rem == Some(0) || clock::CancelToken::any_cancelled(req.cancel) {
            break;
        }
        let found = search::with_optional_stop_frame(&mut eval_clk, rem, |active_clk| {
            node_tasks::incumbent_from_heur_candidate(
                node_tasks::HeurEvalInput {
                    ctx: req.ctx,
                    mip_policy: req.mip_policy,
                    incumbent_bound: None,
                    held_limits: req.exact_held,
                    found_at_node: 0,
                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                    discovery: search::Discovery::new(
                        heur::ExecutionStage::PreLp,
                        metrics::Phase::RootHeuristics,
                        global_clock.cumulative_sub_ticks(),
                    ),
                    cancel: req.cancel,
                },
                cand,
                active_clk,
            )
        });
        let d = eval_clk.take_delta();
        if d.sub_ticks() > 0 {
            delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, d.sub_ticks());
            global_clock.merge_deltas([d]);
        }
        if limit_reached(req, global_clock) {
            return None;
        }
        if found.is_some() {
            return found;
        }
    }

    None
}

#[derive(Clone, Copy, Debug)]
struct JobSpec {
    stage: PreLpStage,
    budget_sub_ticks: u64,
    frame_sub_ticks: u64,
}

struct JobRequest<'a> {
    job_index: usize,
    spec: JobSpec,
    frame_cap_sub_ticks: u64,
    /// Remaining global work, applied as a stop frame only (never a planning budget).
    stop_sub_ticks: Option<u64>,
    km: &'a Arc<crate::kernel::model::Model>,
    structure: &'a Arc<structure::Structure>,
    active_slot: usize,
    mip_policy: &'a policy::MipPolicy,
    seed: Option<&'a [i64]>,
    cancel: Option<&'a clock::CancelToken>,
}

struct JobOutput {
    job_index: usize,
    candidates: Vec<heur::PrimalCandidate>,
    heur_delta: scheduler::SchedulerDelta,
    spent_sub_ticks: u64,
    sub_mip_sub_ticks: u64,
    heur_lp_sub_ticks: u64,
    clock_delta: clock::ClockDelta,
    seed: Option<Vec<i64>>,
}

/// Runs one stage job (a single rule family) in a fresh suite on its own clock.
fn run_pre_lp_job(req: JobRequest<'_>) -> Result<JobOutput, search::SearchError> {
    let mip_policy = req.mip_policy;
    let rule_slice = req
        .spec
        .stage
        .jobs()
        .get(req.job_index..=req.job_index)
        .unwrap_or(&[]);
    // The job clock is labelled by the canonical job index rather than the executing thread:
    // rules seed their random streams from the clock's worker id, so a job draws the same
    // stream whether it runs on the main thread or on any concurrent worker.
    let job_worker = clock::WorkerId::new(u16::try_from(req.job_index).unwrap_or(u16::MAX));
    let mut clk = clock::DetClock::new(job_worker, mip_policy.execution.family_weights());
    let t0 = clk.spent_sub_ticks();
    let mut suite_driver = Box::new(suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge));
    suite_driver.set_shared_model(Some(Arc::clone(req.km)));
    suite_driver.set_pre_lp_seed(req.seed.map(<[i64]>::to_vec));
    let m_snap = metrics::Metrics::new();

    let mut frame = clk.push_bounded_frame_sub_ticks(req.frame_cap_sub_ticks, req.stop_sub_ticks);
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
        sub_presolver: Some(&crate::search::sub_presolve::PresolveAdapter),
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let _ = frame.finish();

    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let sw = suite_driver.last_stage_work();
    let seed = suite_driver.take_pre_lp_seed();

    Ok(JobOutput {
        job_index: req.job_index,
        candidates,
        heur_delta: suite_driver.take_last_delta(),
        spent_sub_ticks: spent,
        sub_mip_sub_ticks: sw.sub_mip_sub_ticks.min(spent),
        heur_lp_sub_ticks: sw.heur_lp_sub_ticks,
        clock_delta: clk.take_delta(),
        seed,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, exec, problem};

    use crate::branch::state;
    use crate::heur::scheduler;
    use crate::kernel::{metrics, model};
    use crate::policy;
    use crate::search::before_lp;

    fn replay_delta(delta: &scheduler::SchedulerDelta) -> scheduler::HeurScheduler {
        let mut sched = scheduler::HeurScheduler::default();
        sched.merge_delta(delta);
        sched
    }

    /// Binary covering model with `nrows` three-term cover rows over `nbin` binaries plus
    /// `ncont` continuous columns, each linked to one binary by `y_k <= 4 x_k`.
    fn cover_model(nrows: usize, nbin: usize, ncont: usize) -> problem::Problem {
        let mut mb = problem::builder::Builder::new();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let vars: Vec<_> = (0..nbin).map(|_| mb.add_binary().unwrap()).collect();
        for r in 0..nrows {
            let a = (r * 3) % nbin;
            let terms = vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get((a + 1) % nbin).copied().unwrap(), 1),
                (vars.get((a + 2) % nbin).copied().unwrap(), 1),
            ];
            mb.add_linear_domain(terms, domain::Range::AtLeast(1), origin)
                .unwrap();
        }
        for k in 0..ncont {
            let y = mb.add_continuous(0, 4).unwrap();
            let x = vars.get(k % nbin).copied().unwrap();
            mb.add_linear_domain(vec![(y, 1), (x, -4)], domain::Range::AtMost(0), origin)
                .unwrap();
        }
        mb.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        mb.build().unwrap()
    }

    fn run_plan(nrows: usize, nbin: usize, ncont: usize, workers: usize) -> before_lp::PreLpPlan {
        let km = model::Model::from_problem(&cover_model(nrows, nbin, ncont)).unwrap();
        match before_lp::BeforeLpGate::decide(
            &policy::BeforeLpGatePolicy::default(),
            &policy::HeurPolicy::default(),
            &km,
            false,
            workers,
        ) {
            before_lp::GateDecision::Run(plan) => plan,
            before_lp::GateDecision::Skip => panic!("expected a pre-LP plan"),
        }
    }

    fn level_ctx(
        prob: problem::Problem,
        mip_policy: &policy::MipPolicy,
    ) -> Arc<state::LevelContext> {
        let mut pre_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let (pre_out, _) = crate::search::restart::run_bounded_presolve(
            &prob,
            mip_policy.presolve,
            milp_core::space::Acceptance::Every,
            mip_policy,
            (&mut g_clk, &mut pre_clk),
            None,
        )
        .expect("presolve ok");
        let prob_arc = Arc::new(prob);
        match pre_out {
            crate::presolve::record::Outcome::Reduced(red) => Arc::new(
                crate::search::restart::build_level_ctx(
                    Arc::new(red.problem),
                    prob_arc,
                    red.postsolve,
                    red.structure,
                    0,
                )
                .expect("ctx"),
            ),
            crate::presolve::record::Outcome::Unchanged {
                postsolve,
                structure,
                ..
            } => Arc::new(
                crate::search::restart::build_level_ctx(
                    Arc::clone(&prob_arc),
                    prob_arc,
                    *postsolve,
                    *structure,
                    0,
                )
                .expect("ctx"),
            ),
            other => panic!("unexpected presolve outcome: {other:?}"),
        }
    }

    fn pool_execution(workers: u16) -> exec::Execution {
        if workers <= 1 {
            return exec::Execution::Inline;
        }
        let count = exec::WorkerCount::new(workers).expect("workers");
        exec::Execution::Pool {
            pool: exec::ThreadPool::new(exec::ThreadPoolConfig::new(count)).expect("pool"),
            workers: count,
        }
    }

    fn execute_gate(
        ctx: &Arc<state::LevelContext>,
        mip_policy: &policy::MipPolicy,
        workers: u16,
        has_incumbent: bool,
    ) -> Option<before_lp::BeforeLpOutcome> {
        execute_gate_capped(ctx, mip_policy, workers, has_incumbent, None)
    }

    fn execute_gate_capped(
        ctx: &Arc<state::LevelContext>,
        mip_policy: &policy::MipPolicy,
        workers: u16,
        has_incumbent: bool,
        outer_cap_sub_ticks: Option<u64>,
    ) -> Option<before_lp::BeforeLpOutcome> {
        let execution = pool_execution(workers);
        let decision = before_lp::BeforeLpGate::decide(
            &mip_policy.search.before_lp_gate,
            &mip_policy.heur,
            &ctx.problems.kernel_model,
            has_incumbent,
            usize::from(workers),
        );
        if decision == before_lp::GateDecision::Skip {
            return None;
        }
        let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
        Some(
            before_lp::BeforeLpGate::execute(
                before_lp::BeforeLpExecRequest {
                    ctx,
                    mip_policy,
                    execution: &execution,
                    decision,
                    exact_held: &[],
                    outer_cap_sub_ticks,
                    cancel: None,
                },
                &mut g_clk,
            )
            .expect("gate ok"),
        )
    }

    #[test]
    fn stage_limits_grow_smoothly_with_model_size_without_a_ceiling() {
        let gate = policy::BeforeLpGatePolicy::default();
        for limit in [
            gate.propagation,
            gate.box_repair,
            gate.fix_propagate,
            gate.constructive,
            gate.walk_repair,
        ] {
            let mut prev = 0_u64;
            for nnz in [10_u64, 1_000, 100_000, 10_000_000, 1_000_000_000] {
                let cur = limit.sub_ticks(nnz, nnz / 4);
                assert!(cur > prev, "stage limit must grow strictly with size");
                let expected_wu = u64::from(limit.base_work_units.get())
                    + u64::from(limit.work_per_nnz.get()) * nnz
                    + u64::from(limit.work_per_integer.get()) * (nnz / 4);
                assert_eq!(cur, clock::DetClock::work_units_to_sub_ticks(expected_wu));
                prev = cur;
            }
        }
    }

    #[test]
    fn plan_ladder_scales_stage_budgets_and_is_identical_for_one_and_four_workers() {
        let mut prev: Option<before_lp::PreLpPlan> = None;
        for (nrows, nbin) in [(10_usize, 40_usize), (40, 400), (200, 1_200), (800, 4_000)] {
            let one = run_plan(nrows, nbin, 0, 1);
            let four = run_plan(nrows, nbin, 0, 4);
            assert_eq!(one.race_workers, 1);
            assert_eq!(four.race_workers, 4);
            assert_eq!(
                one.stages, four.stages,
                "per-job effort must not depend on threads"
            );
            assert_eq!(one.propagation_sub_ticks, four.propagation_sub_ticks);
            for (idx, stage_plan) in one.stages.iter().enumerate() {
                assert_eq!(
                    Some(&stage_plan.stage),
                    before_lp::PreLpStage::CANONICAL.get(idx)
                );
                assert!(stage_plan.job_budget_sub_ticks() > 0);
            }
            if let Some(p) = prev {
                for (a, b) in p.stages.iter().zip(one.stages.iter()) {
                    assert!(b.limit_sub_ticks > a.limit_sub_ticks);
                }
            }
            prev = Some(one);
        }
    }

    #[test]
    fn gate_skips_with_incumbent_disabled_policy_or_no_integer_columns() {
        let gate = policy::BeforeLpGatePolicy::default();
        let heur = policy::HeurPolicy::default();
        let km = model::Model::from_problem(&cover_model(10, 40, 0)).unwrap();
        assert_eq!(
            before_lp::BeforeLpGate::decide(&gate, &heur, &km, true, 4),
            before_lp::GateDecision::Skip
        );
        let mut off = gate;
        off.enabled = policy::Switch::Off;
        assert_eq!(
            before_lp::BeforeLpGate::decide(&off, &heur, &km, false, 4),
            before_lp::GateDecision::Skip
        );
        let mut heur_off = heur;
        heur_off.enabled = policy::Switch::Off;
        assert_eq!(
            before_lp::BeforeLpGate::decide(&gate, &heur_off, &km, false, 4),
            before_lp::GateDecision::Skip
        );

        let mut mb = problem::builder::Builder::new();
        let y = mb.add_continuous(0, 3).unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(y, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let lp_only = model::Model::from_problem(&mb.build().unwrap()).unwrap();
        assert_eq!(
            before_lp::BeforeLpGate::decide(&gate, &heur, &lp_only, false, 4),
            before_lp::GateDecision::Skip
        );
    }

    #[test]
    fn pipeline_stops_at_first_incumbent_across_sizes_and_workers() {
        let mip_policy = policy::MipPolicy::default();
        for (nrows, nbin, k_cap) in [(30_usize, 12_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            let prob = build_cond_card_cover_level0_problem(nrows, nbin, k_cap, 1);
            let ctx = level_ctx(prob, &mip_policy);
            assert!(
                execute_gate(&ctx, &mip_policy, 1, true).is_none(),
                "a carried incumbent skips the pre-LP block"
            );
            let mut objectives = Vec::new();
            for workers in [1_u16, 4] {
                let Some(out) = execute_gate(&ctx, &mip_policy, workers, false) else {
                    continue;
                };
                let best = out
                    .best_candidate
                    .as_ref()
                    .unwrap_or_else(|| panic!("no pre-LP incumbent ({nrows}x{nbin}, w={workers})"));
                objectives.push((best.point.objective.clone(), best.point.values.clone()));
                let out_sched = replay_delta(&out.heur_delta);
                let stage_calls: Vec<u64> = before_lp::PreLpStage::CANONICAL
                    .iter()
                    .map(|stage| {
                        stage
                            .jobs()
                            .iter()
                            .map(|rule| out_sched.account(*rule).calls)
                            .sum()
                    })
                    .collect();
                let last_run = stage_calls
                    .iter()
                    .rposition(|&c| c > 0)
                    .expect("a stage ran");
                let found_stage = before_lp::PreLpStage::CANONICAL
                    .iter()
                    .position(|stage| {
                        stage
                            .jobs()
                            .iter()
                            .any(|rule| out_sched.account(*rule).successes > 0)
                    })
                    .expect("a stage reported the incumbent");
                assert_eq!(
                    last_run, found_stage,
                    "stages after the first incumbent must not run ({nrows}x{nbin}, w={workers})"
                );
                if workers == 1 {
                    let found_jobs =
                        before_lp::PreLpStage::CANONICAL
                            .get(found_stage)
                            .map_or(0, |stage| {
                                stage
                                    .jobs()
                                    .iter()
                                    .filter(|rule| out_sched.account(**rule).successes > 0)
                                    .count()
                            });
                    assert_eq!(found_jobs, 1, "sequential jobs stop at the first incumbent");
                }
            }
            assert_eq!(
                objectives.len(),
                2,
                "both worker counts must run the pipeline"
            );
            if let [a, b] = objectives.as_slice() {
                assert_eq!(a, b, "1 and 4 workers must accept the same incumbent");
            }
        }
    }

    #[test]
    fn pipeline_spend_stays_within_stage_limits() {
        let mip_policy = policy::MipPolicy::default();
        for (items, groups, k_cap) in [(30_usize, 12_usize, 2_usize), (100, 30, 3)] {
            let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, 0);
            let ctx = level_ctx(prob, &mip_policy);
            let out = execute_gate(&ctx, &mip_policy, 1, false).expect("gate runs");
            let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
                &mip_policy.search.before_lp_gate,
                &mip_policy.heur,
                &ctx.problems.kernel_model,
                false,
                1,
            ) else {
                panic!("expected a plan");
            };
            let total_limit: u64 = plan.stages.iter().map(|s| s.limit_sub_ticks).sum();
            let out_sched = replay_delta(&out.heur_delta);
            let spent: u64 = crate::heur::RuleFamily::ALL
                .iter()
                .map(|r| out_sched.account(*r).work_spent_sub_ticks)
                .sum();
            assert!(
                spent <= total_limit.saturating_mul(2),
                "pre-LP spend {spent} far exceeded stage limits {total_limit}"
            );
        }
    }

    #[test]
    fn few_integer_columns_in_a_large_continuous_model_still_run_the_pipeline() {
        // A handful of integer columns among thousands of continuous ones round the per-mille
        // integer density to zero; the gate must still run on the exact integer count.
        let mut prev_limit = 0_u64;
        for (nbin, ncont) in [(3_usize, 6_000_usize), (4, 8_000), (5, 10_000)] {
            let km = model::Model::from_problem(&cover_model(1, nbin, ncont)).unwrap();
            assert_eq!(km.num_integer_cols(), nbin);
            assert_eq!(
                km.integer_density_per_mille().get(),
                0,
                "density rounds to zero"
            );
            let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
                &policy::BeforeLpGatePolicy::default(),
                &policy::HeurPolicy::default(),
                &km,
                false,
                1,
            ) else {
                panic!("a model with integer columns must run the pre-LP pipeline");
            };
            let limit = plan.stages.first().map_or(0, |s| s.limit_sub_ticks);
            assert!(limit > prev_limit);
            prev_limit = limit;
        }
    }

    #[test]
    fn outer_cap_bounds_the_pipeline_and_keeps_worker_parity() {
        let mip_policy = policy::MipPolicy::default();
        for (items, groups, k_cap) in [(30_usize, 12_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, 2);
            let ctx = level_ctx(prob, &mip_policy);
            for cap in [
                clock::DetClock::work_units_to_sub_ticks(2_048),
                clock::DetClock::work_units_to_sub_ticks(4_096),
                clock::DetClock::work_units_to_sub_ticks(65_536),
            ] {
                let mut found = Vec::new();
                for workers in [1_u16, 2, 4] {
                    let out = execute_gate_capped(&ctx, &mip_policy, workers, false, Some(cap))
                        .expect("gate runs");
                    let out_sched = replay_delta(&out.heur_delta);
                    let spent: u64 = crate::heur::RuleFamily::ALL
                        .iter()
                        .map(|r| out_sched.account(*r).work_spent_sub_ticks)
                        .sum();
                    // Root propagation (its honestly charged setup included) is paid from the
                    // same outer cap; jobs run whenever it leaves any of the cap over.
                    let propagation = out
                        .delta
                        .phase_sub_ticks
                        .get(metrics::Phase::PropagationConflict.index())
                        .copied()
                        .unwrap_or(0);
                    assert!(
                        spent > 0 || propagation >= cap,
                        "the capped pipeline still runs its jobs ({items}x{groups}, cap {cap})"
                    );
                    assert!(
                        spent <= cap,
                        "pre-LP jobs spent {spent} past the outer cap {cap} (w={workers})"
                    );
                    found.push(
                        out.best_candidate
                            .as_ref()
                            .map(|b| (b.point.objective.clone(), b.point.values.clone())),
                    );
                }
                assert!(
                    found.windows(2).all(|w| w.first() == w.get(1)),
                    "1, 2 and 4 workers must accept the same incumbent under cap {cap} \
                     ({items}x{groups}, K={k_cap})"
                );
            }
        }
    }

    fn build_cond_card_cover_level0_problem(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_idx: u64,
    ) -> problem::Problem {
        let mut rng = clock::DeterministicRng::new(
            0x636f_6e64_6361_7264_u64 ^ (items as u64),
            0,
            0,
            clock::WorkerId::MAIN,
        );
        let mut group_order: Vec<usize> = (0..groups).collect();
        for i in (1..group_order.len()).rev() {
            let j =
                usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            group_order.swap(i, j);
        }
        let mut planted_slot = vec![None; groups];
        for (slot, &g) in group_order.iter().take(k_cap).enumerate() {
            if let Some(dst) = planted_slot.get_mut(g) {
                *dst = Some(slot);
            }
        }

        let miss_lo = (items * 10 / 100).max(2);
        let miss_hi = (items * 15 / 100).max(miss_lo);
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for slot_opt in planted_slot {
            let span = miss_hi.saturating_sub(miss_lo).saturating_add(1);
            let miss_count = miss_lo
                + usize::try_from(rng.next_bounded(u64::try_from(span).unwrap_or(1))).unwrap_or(0);
            let mut missed = vec![false; items];
            let mut missed_cnt = 0_usize;
            let mut candidates: Vec<usize> = match slot_opt {
                Some(slot) => {
                    if k_cap == 3 {
                        for other_slot in 0..k_cap {
                            if other_slot != slot
                                && let Some(flag) = missed.get_mut(other_slot)
                                && !*flag
                            {
                                *flag = true;
                                missed_cnt = missed_cnt.saturating_add(1);
                            }
                        }
                    }
                    (0..items)
                        .filter(|&p| p % k_cap != slot && !missed.get(p).copied().unwrap_or(false))
                        .collect()
                }
                None => (0..items).collect(),
            };
            for i in (1..candidates.len()).rev() {
                let j = usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                candidates.swap(i, j);
            }
            for p in candidates {
                if missed_cnt >= miss_count {
                    break;
                }
                if let Some(flag) = missed.get_mut(p)
                    && !*flag
                {
                    *flag = true;
                    missed_cnt = missed_cnt.saturating_add(1);
                }
            }
            let covered: Vec<usize> = (0..items)
                .filter(|&p| !missed.get(p).copied().unwrap_or(false))
                .collect();
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 4;
        let total = n_base + x_specs.len();
        let mut col_order: Vec<usize> = (0..total).collect();
        if perm_idx > 0 {
            let mut p_rng = clock::DeterministicRng::new(
                0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(perm_idx) ^ (items as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..col_order.len()).rev() {
                let j = usize::try_from(p_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                col_order.swap(i, j);
            }
        }

        let mut mb = problem::builder::Builder::new();
        let mut log_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &col_order {
            let cid = if log_idx == groups + 2 {
                mb.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                    .unwrap()
            } else if log_idx == groups + 3 {
                mb.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .unwrap()
            } else {
                mb.add_binary().unwrap()
            };
            if let Some(slot) = log_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| log_to_col.get(g).copied())
            .collect();
        let v_col = log_to_col.get(groups).copied().unwrap();
        let v_off_col = log_to_col.get(groups + 1).copied().unwrap();
        let excess_col = log_to_col.get(groups + 2).copied().unwrap();
        let t_max_col = log_to_col.get(groups + 3).copied().unwrap();
        let tag = problem::constraint::Tag::new(0);
        let origin = problem::constraint::Origin::Model(tag);

        let mut rows: Vec<(Vec<(problem::column::Id, i64)>, domain::Range)> = Vec::new();
        rows.push((vec![(v_col, 1), (v_off_col, 1)], domain::Range::Equal(1)));
        let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1)).collect();
        excess_terms.push((excess_col, -1));
        rows.push((excess_terms, domain::Range::AtMost(1)));
        rows.push((
            u_cols.iter().map(|&u| (u, 1)).collect(),
            domain::Range::AtMost(i64::try_from(k_cap).unwrap_or(2)),
        ));

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max_col, -1)]; groups];
        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = log_to_col.get(n_base + x_idx).copied().unwrap();
            let u_g = u_cols.get(g).copied().unwrap();
            rows.push((vec![(x_col, 1), (u_g, -1)], domain::Range::AtMost(0)));
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g * 7 + p * 11) % 21) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
        }
        for er in epi_rows {
            rows.push((er, domain::Range::AtMost(0)));
        }
        for ir in item_rows {
            rows.push((ir, domain::Range::Equal(1)));
        }

        if perm_idx > 0 {
            let mut r_rng = clock::DeterministicRng::new(
                0x517c_c1b7_2722_0a95_u64.wrapping_mul(perm_idx) ^ (groups as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..rows.len()).rev() {
                let j = usize::try_from(r_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                rows.swap(i, j);
            }
        }

        for (terms, range) in rows {
            mb.add_linear_domain(terms, range, origin).unwrap();
        }
        mb.add_indicator(
            v_off_col,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(excess_col, 1)],
            problem::scalar::LinearRange::le(0),
            origin,
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(v_col, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        mb.build().unwrap()
    }

    #[test]
    fn before_lp_gate_finds_cond_card_cover_feasibility_across_permutations() {
        let mip_policy = policy::MipPolicy::default();
        for &(items, groups, k_cap) in &[(60_usize, 25_usize, 2_usize), (100, 30, 3)] {
            for perm_idx in [0_u64, 1, 2] {
                let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, perm_idx);
                let ctx = level_ctx(prob, &mip_policy);
                for workers in [1_u16, 4] {
                    let out = execute_gate(&ctx, &mip_policy, workers, false).expect("gate runs");
                    assert!(
                        out.best_candidate.is_some(),
                        "pre-LP pipeline (w={workers}) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                    );
                }
            }
        }
    }

    #[test]
    fn before_lp_plan_scales_monotonically_with_nnz_and_seeds_search_regime() {
        let mut prev_walk = 0_u64;
        for scale in [16_usize, 64, 256, 1_024, 4_096] {
            let km = model::Model::from_problem(&cover_model(
                scale,
                scale.saturating_mul(2),
                scale.saturating_mul(12),
            ))
            .unwrap();
            let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
                &policy::BeforeLpGatePolicy::default(),
                &policy::HeurPolicy::default(),
                &km,
                false,
                1,
            ) else {
                panic!("expected pre-LP plan");
            };
            let walk_limit = plan
                .stages
                .iter()
                .find(|s| s.stage == before_lp::PreLpStage::WalkRepair)
                .map_or(0, |s| s.limit_sub_ticks);
            assert!(
                walk_limit > prev_walk,
                "scale={scale}: must stay strictly increasing"
            );
            prev_walk = walk_limit;
        }

        let mip_policy = policy::MipPolicy::default();
        let prob = build_cond_card_cover_level0_problem(30, 12, 2, 0);
        let ctx = level_ctx(prob, &mip_policy);
        let out = execute_gate(&ctx, &mip_policy, 1, false).expect("gate runs");
        let mut m = crate::kernel::metrics::Metrics::new();
        m.merge_delta(&out.delta);
        let out_sched = replay_delta(&out.heur_delta);
        let reg = crate::kernel::regime::SearchRegime::from_bounds_and_metrics(
            out.best_candidate.as_ref().map(|r| &r.point.objective),
            out.best_candidate.as_ref().map(|r| r.found_work_sub_ticks),
            None,
            &m,
            out_sched.global_consecutive_misses(),
            crate::kernel::regime::RegimeConfig::default(),
        );
        assert_eq!(
            reg.incumbent_state(),
            if out.best_candidate.is_some() {
                crate::kernel::regime::IncumbentState::Present
            } else {
                crate::kernel::regime::IncumbentState::Absent
            }
        );
    }

    #[test]
    fn before_lp_gate_policy_independently_gates_before_lp_decide() {
        let km = model::Model::from_problem(&cover_model(12, 24, 60)).unwrap();
        let heur_on = policy::HeurPolicy::default();

        let gate_allow_with_incumbent = policy::BeforeLpGatePolicy {
            skip_when_incumbent_present: policy::Switch::Off,
            ..policy::BeforeLpGatePolicy::default()
        };
        assert!(matches!(
            before_lp::BeforeLpGate::decide(&gate_allow_with_incumbent, &heur_on, &km, true, 1),
            before_lp::GateDecision::Run(_)
        ));

        let gate_skip_with_incumbent = policy::BeforeLpGatePolicy {
            skip_when_incumbent_present: policy::Switch::On,
            ..gate_allow_with_incumbent
        };
        assert!(matches!(
            before_lp::BeforeLpGate::decide(&gate_skip_with_incumbent, &heur_on, &km, true, 1),
            before_lp::GateDecision::Skip
        ));

        let gate_off = policy::BeforeLpGatePolicy {
            enabled: policy::Switch::Off,
            ..gate_allow_with_incumbent
        };
        assert!(matches!(
            before_lp::BeforeLpGate::decide(&gate_off, &heur_on, &km, false, 1),
            before_lp::GateDecision::Skip
        ));
    }

    #[test]
    fn calibrated_before_lp_stages_cover_metered_passes_across_sizes() {
        // Parametric continuity check: calibrated `BeforeLpGatePolicy::default()` job budgets must
        // cover metered core pre-LP passes (`Rounding`, `LockFixing`, `DepGraph`, `RapidClique`,
        // `FeasibilityJump`) across pure-integer and mixed-integer scaling ladders.
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.presolve.enabled = policy::Switch::Off;

        let make_mixed_assign = |groups: usize, width: usize| -> problem::Problem {
            let mut mb = problem::builder::Builder::new();
            let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let mut bins = Vec::with_capacity(groups.saturating_mul(width));
            for _ in 0..groups.saturating_mul(width) {
                bins.push(mb.add_binary().expect("bin"));
            }
            for g in 0..groups {
                let row: Vec<_> = (0..width)
                    .filter_map(|j| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                    .collect();
                mb.add_linear_domain(row, domain::Range::Equal(1), origin)
                    .expect("assign");
            }
            for j in 0..width {
                let row: Vec<_> = (0..groups)
                    .filter_map(|g| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                    .collect();
                let rhs = i64::try_from((groups / width).max(1)).unwrap_or(1);
                mb.add_linear_domain(row, domain::Range::AtLeast(rhs), origin)
                    .expect("cov");
            }
            let mut obj = Vec::new();
            for (idx, &x) in bins.iter().enumerate() {
                let y = mb.add_continuous(0, 10).expect("cont");
                mb.add_linear_domain(vec![(y, 1), (x, -3)], domain::Range::AtLeast(1), origin)
                    .expect("link");
                obj.push((x, i64::try_from(1 + (idx % 7)).unwrap_or(1)));
                obj.push((y, 2));
            }
            mb.add_level(
                problem::objective::Sense::Minimize,
                obj,
                0_i64,
                problem::objective::HoldRule::exact(),
            )
            .expect("obj");
            mb.build().expect("prob")
        };

        let make_pure_assign = |groups: usize, width: usize| -> problem::Problem {
            let mut mb = problem::builder::Builder::new();
            let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let mut bins = Vec::with_capacity(groups.saturating_mul(width));
            for _ in 0..groups.saturating_mul(width) {
                bins.push(mb.add_binary().expect("bin"));
            }
            for g in 0..groups {
                let row: Vec<_> = (0..width)
                    .filter_map(|j| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                    .collect();
                mb.add_linear_domain(row, domain::Range::Equal(1), origin)
                    .expect("assign");
            }
            for j in 0..width {
                let row: Vec<_> = (0..groups)
                    .filter_map(|g| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                    .collect();
                let rhs = i64::try_from((groups / width).max(1)).unwrap_or(1);
                mb.add_linear_domain(row, domain::Range::AtMost(rhs + 1), origin)
                    .expect("cap");
            }
            let obj: Vec<_> = bins
                .iter()
                .enumerate()
                .map(|(i, &x)| (x, i64::try_from(1 + ((i * 5) % 11)).unwrap_or(1)))
                .collect();
            mb.add_level(
                problem::objective::Sense::Minimize,
                obj,
                0_i64,
                problem::objective::HoldRule::exact(),
            )
            .expect("obj");
            mb.build().expect("prob")
        };

        for (label, prob, is_mixed) in [
            ("pure_assign_64x16", make_pure_assign(64, 16), false),
            ("pure_assign_256x16", make_pure_assign(256, 16), false),
            ("mixed_assign_40x8", make_mixed_assign(40, 8), true),
            ("mixed_assign_120x8", make_mixed_assign(120, 8), true),
        ] {
            let ctx = level_ctx(prob, &mip_policy);
            let km = &ctx.problems.kernel_model;
            let st = &ctx.problems.structure;
            let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
                &mip_policy.search.before_lp_gate,
                &mip_policy.heur,
                km,
                false,
                1,
            ) else {
                panic!("{label}: gate must run");
            };

            let run_job = |stage: before_lp::PreLpStage, job_index: usize| {
                let stage_plan = plan
                    .stages
                    .iter()
                    .find(|s| s.stage == stage)
                    .expect("stage plan");
                let cap = stage_plan.job_budget_sub_ticks();
                let spec = super::JobSpec {
                    stage,
                    budget_sub_ticks: cap,
                    frame_sub_ticks: cap,
                };
                super::run_pre_lp_job(super::JobRequest {
                    job_index,
                    spec,
                    frame_cap_sub_ticks: cap,
                    stop_sub_ticks: None,
                    km,
                    structure: st,
                    active_slot: 0,
                    mip_policy: &mip_policy,
                    seed: None,
                    cancel: None,
                })
                .expect("job")
            };

            // BoxRepair / Rounding, FixPropagate / LockFixing + DepGraph, Constructive /
            // RapidClique, WalkRepair / FeasibilityJump.
            let round_out = run_job(before_lp::PreLpStage::BoxRepair, 0);
            let lock_out = run_job(before_lp::PreLpStage::FixPropagate, 0);
            let clique_out = run_job(before_lp::PreLpStage::Constructive, 0);
            let walk_out = run_job(before_lp::PreLpStage::WalkRepair, 0);

            assert!(
                !clique_out.candidates.is_empty(),
                "{label}: RapidClique must yield candidate within calibrated Constructive budget"
            );
            assert!(
                !walk_out.candidates.is_empty(),
                "{label}: WalkRepair must yield candidate within calibrated WalkRepair budget"
            );
            if !is_mixed {
                let dep_out = run_job(before_lp::PreLpStage::FixPropagate, 1);
                assert!(
                    !lock_out.candidates.is_empty(),
                    "{label}: LockFixing must yield candidate within calibrated FixPropagate budget"
                );
                assert!(
                    !round_out.candidates.is_empty(),
                    "{label}: Rounding must yield candidate within calibrated BoxRepair budget"
                );
                assert!(
                    !dep_out.candidates.is_empty(),
                    "{label}: DepGraph must yield candidate within calibrated FixPropagate budget"
                );
            } else {
                // On mixed models without direct rounding solutions, verify LockFixing completes
                // its metered scan/order pass (`spent > 0`) and yields a full pipeline incumbent.
                assert!(lock_out.spent_sub_ticks > 0);
                let gate_out = execute_gate(&ctx, &mip_policy, 4, false).expect("gate runs");
                assert!(
                    gate_out.best_candidate.is_some(),
                    "{label}: 4-worker pre-LP pipeline must find feasible incumbent"
                );
            }
        }
    }

    #[test]
    fn total_work_cap_bounds_stages_and_pipeline_across_size_ladder() {
        // Parametric continuity: across small, medium, large, and huge models,
        // `BeforeLpGate::decide` keeps `total_cap_sub_ticks <= total_work_cap`, keeps
        // `propagation + early stages` within the 66% early share without inflating any stage
        // past its model-local limit or starving any early stage or `WalkRepair` (which retains
        // its >= 34% share), bounds `WalkRepair` by `total_work_cap`, and stays strictly
        // invariant to worker count.
        let gate = policy::BeforeLpGatePolicy {
            total_work_cap: policy::DetBudget::from_ticks(128),
            ..policy::BeforeLpGatePolicy::default()
        };
        let heur = policy::HeurPolicy::default();
        let cap_sub = gate.total_work_cap.sub_ticks();
        let early_cap_sub = super::early_stage_cap_sub_ticks(cap_sub);
        let walk_floor_sub = cap_sub.saturating_sub(early_cap_sub);

        let mut prev_total = 0_u64;
        for (nrows, nbin, ncont) in [
            (16_usize, 32_usize, 0_usize),
            (120, 240, 60),
            (600, 1_200, 300),
            (2_400, 4_800, 1_200),
            (9_600, 19_200, 2_400),
        ] {
            let km = model::Model::from_problem(&cover_model(nrows, nbin, ncont)).unwrap();
            let before_lp::GateDecision::Run(p1) =
                before_lp::BeforeLpGate::decide(&gate, &heur, &km, false, 1)
            else {
                panic!("expected plan");
            };
            let before_lp::GateDecision::Run(p4) =
                before_lp::BeforeLpGate::decide(&gate, &heur, &km, false, 4)
            else {
                panic!("expected plan");
            };
            assert!(p1.total_cap_sub_ticks <= cap_sub);
            assert!(p1.total_cap_sub_ticks >= prev_total);
            prev_total = p1.total_cap_sub_ticks;
            assert_eq!(p1.total_cap_sub_ticks, p4.total_cap_sub_ticks);
            assert_eq!(p1.stages, p4.stages);
            assert_eq!(p1.propagation_sub_ticks, p4.propagation_sub_ticks);
            assert!(p1.propagation_sub_ticks <= early_cap_sub);

            let early_stage_sum: u64 = p1
                .stages
                .iter()
                .filter(|s| s.stage != before_lp::PreLpStage::WalkRepair)
                .map(|s| s.limit_sub_ticks)
                .sum();
            assert!(
                p1.propagation_sub_ticks.saturating_add(early_stage_sum)
                    <= early_cap_sub.saturating_add(4),
                "{nrows}x{nbin}: early pipeline {} exceeded early cap {early_cap_sub}",
                p1.propagation_sub_ticks.saturating_add(early_stage_sum)
            );

            for stage_plan in &p1.stages {
                assert!(stage_plan.limit_sub_ticks > 0);
                if stage_plan.stage == before_lp::PreLpStage::WalkRepair {
                    let raw_walk = gate
                        .walk_repair
                        .sub_ticks(
                            u64::try_from(km.total_nnz()).unwrap_or(u64::MAX),
                            u64::try_from(km.num_integer_cols()).unwrap_or(u64::MAX),
                        )
                        .max(1);
                    assert!(stage_plan.limit_sub_ticks <= cap_sub);
                    assert!(
                        stage_plan.limit_sub_ticks >= walk_floor_sub.min(raw_walk),
                        "{nrows}x{nbin}: WalkRepair ({}) fell below floor {}",
                        stage_plan.limit_sub_ticks,
                        walk_floor_sub.min(raw_walk)
                    );
                } else {
                    let raw_early = stage_plan
                        .stage
                        .limit(&gate)
                        .sub_ticks(
                            u64::try_from(km.total_nnz()).unwrap_or(u64::MAX),
                            u64::try_from(km.num_integer_cols()).unwrap_or(u64::MAX),
                        )
                        .max(1);
                    assert!(
                        stage_plan.limit_sub_ticks <= raw_early,
                        "{nrows}x{nbin}: early stage {:?} ({}) was inflated above raw limit ({raw_early})",
                        stage_plan.stage,
                        stage_plan.limit_sub_ticks
                    );
                    assert!(
                        stage_plan.limit_sub_ticks <= early_cap_sub,
                        "{nrows}x{nbin}: early stage {:?} ({}) exceeded early cap {}",
                        stage_plan.stage,
                        stage_plan.limit_sub_ticks,
                        early_cap_sub
                    );
                }
            }
        }
    }

    #[test]
    fn total_work_cap_is_prefix_deterministic_across_global_work_limits() {
        // Strict prefix determinism: varying `search.budgets.level_work_limit` across L, 2*L,
        // and Unlimited (`None`) never alters `BeforeLpGate::decide` or pre-limit execution.
        let base_policy = policy::MipPolicy {
            search: policy::SearchPolicy {
                before_lp_gate: policy::BeforeLpGatePolicy {
                    total_work_cap: policy::DetBudget::from_ticks(64),
                    ..policy::BeforeLpGatePolicy::default()
                },
                ..policy::SearchPolicy::default()
            },
            ..policy::MipPolicy::default()
        };
        let prob = build_cond_card_cover_level0_problem(60, 24, 2, 1);
        let ctx = level_ctx(prob, &base_policy);
        let km = &ctx.problems.kernel_model;

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let limit_l = policy::DetBudget::from_sub_ticks(wu(34_816));
        let limit_2l = policy::DetBudget::from_sub_ticks(wu(69_632));

        let mut plans = Vec::new();
        let mut outcomes = Vec::new();
        for budget in [Some(limit_l), Some(limit_2l), None] {
            let mut pol = base_policy;
            pol.search.budgets.level_work_limit = budget;
            let decision = before_lp::BeforeLpGate::decide(
                &pol.search.before_lp_gate,
                &pol.heur,
                km,
                false,
                1,
            );
            let before_lp::GateDecision::Run(plan) = decision else {
                panic!("gate must run");
            };
            plans.push(plan);

            let mut g_clk = clock::GlobalClock::new(pol.execution.family_weights());
            let exec = pool_execution(1);
            let out = before_lp::BeforeLpGate::execute(
                before_lp::BeforeLpExecRequest {
                    ctx: &ctx,
                    mip_policy: &pol,
                    execution: &exec,
                    decision,
                    exact_held: &[],
                    outer_cap_sub_ticks: None,
                    cancel: None,
                },
                &mut g_clk,
            )
            .expect("gate executes");
            let out_sched = replay_delta(&out.heur_delta);
            let spent: u64 = crate::heur::RuleFamily::ALL
                .iter()
                .map(|r| out_sched.account(*r).work_spent_sub_ticks)
                .sum();
            assert!(spent <= plan.total_cap_sub_ticks);
            outcomes.push((
                g_clk.cumulative_sub_ticks(),
                out.best_candidate.as_ref().map(|b| b.point.values.clone()),
            ));
        }

        assert_eq!(plans.first(), plans.get(1));
        assert_eq!(plans.first(), plans.get(2));
        // On the 2*L and Unlimited runs (both above `total_work_cap`), outcomes are identical,
        // and the L run spends at most L without altering the shared decision plan.
        assert_eq!(outcomes.get(1), outcomes.get(2));
        if let Some((spent_l, _)) = outcomes.first() {
            assert!(*spent_l <= limit_l.sub_ticks().saturating_add(wu(4_096)));
        }
    }

    #[test]
    fn walk_repair_retains_guaranteed_share_when_early_stages_saturate_across_ladder() {
        // Parametric continuity: even when `total_work_cap` is tight relative to model size so
        // early stages hit their proportional 66% ceiling without solving, `WalkRepair` retains
        // its guaranteed >= 34% share (`FeasibilityJump` still runs) and total spend stays
        // bounded by `total_work_cap`.
        let gate_policy = policy::BeforeLpGatePolicy {
            total_work_cap: policy::DetBudget::from_ticks(16),
            ..policy::BeforeLpGatePolicy::default()
        };
        for &(nrows, nbin) in &[(40_usize, 80_usize), (120, 240)] {
            // Infeasible-by-pair-conflict covering-style model (forces all pre-LP stages to run).
            let mut mb = problem::builder::Builder::new();
            let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let vars: Vec<_> = (0..nbin).map(|_| mb.add_binary().unwrap()).collect();
            for r in 0..nrows {
                let a = (r * 3) % nbin;
                let b = (a + 1) % nbin;
                let c = (a + 2) % nbin;
                mb.add_linear_domain(
                    vec![
                        (vars.get(a).copied().unwrap(), 1),
                        (vars.get(b).copied().unwrap(), 1),
                        (vars.get(c).copied().unwrap(), 1),
                    ],
                    domain::Range::AtLeast(1),
                    origin,
                )
                .unwrap();
            }
            // Conflicting parity on the first two columns undetected by simple root bounds until
            // local search/branching, wait: x0 + x1 >= 2 and x0 + x1 <= 0 would be detected by
            // root prop; use a 3-SAT style contradiction x0+x1<=1, x1+x2<=1, x0+x2<=1, x0+x1+x2>=2.
            let x0 = vars.first().copied().unwrap();
            let x1 = vars.get(1).copied().unwrap();
            let x2 = vars.get(2).copied().unwrap();
            mb.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), origin)
                .unwrap();
            mb.add_linear_domain(vec![(x1, 1), (x2, 1)], domain::Range::AtMost(1), origin)
                .unwrap();
            mb.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(1), origin)
                .unwrap();
            mb.add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtLeast(2),
                origin,
            )
            .unwrap();
            mb.add_level(
                problem::objective::Sense::Minimize,
                vars.iter().map(|&v| (v, 1)),
                0,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let mut pol = policy::MipPolicy {
                search: policy::SearchPolicy {
                    before_lp_gate: gate_policy,
                    ..policy::SearchPolicy::default()
                },
                ..policy::MipPolicy::default()
            };
            pol.presolve.enabled = policy::Switch::Off;
            let ctx = level_ctx(prob, &pol);
            let out = execute_gate(&ctx, &pol, 1, false).expect("gate runs");
            assert!(out.best_candidate.is_none());
            let sched = replay_delta(&out.heur_delta);
            let fj = sched.account(crate::heur::RuleFamily::FeasibilityJump);
            assert!(
                fj.calls > 0 && fj.work_spent_sub_ticks > 0,
                "{nrows}x{nbin}: WalkRepair was starved (calls={}, spent={})",
                fj.calls,
                fj.work_spent_sub_ticks
            );
            let total_spent: u64 = crate::heur::RuleFamily::ALL
                .iter()
                .map(|r| sched.account(*r).work_spent_sub_ticks)
                .sum();
            assert!(
                total_spent
                    <= gate_policy
                        .total_work_cap
                        .sub_ticks()
                        .saturating_add(clock::DetClock::SUB_TICKS_PER_TICK.saturating_mul(2))
            );
        }
    }
}
