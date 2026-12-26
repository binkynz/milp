//! Pre-LP job descriptor, request, and output records shared across sequential and parallel
//! execution of `BeforeLpGate`.

use std::sync::Arc;

use milp_core::clock;
use milp_heur::{self as heur, manager, scheduler};
use milp_model::kernel::{metrics, model, structure};
use milp_model::{ablation, policy};

#[derive(Clone, Copy, Debug)]
pub(super) struct JobSpec {
    pub(super) stage: super::PreLpStage,
    pub(super) budget_sub_ticks: u64,
    pub(super) frame_sub_ticks: u64,
}

pub(super) struct JobRequest<'a> {
    pub(super) job_index: usize,
    pub(super) spec: JobSpec,
    pub(super) frame_cap_sub_ticks: u64,
    /// Remaining global work, applied as a stop frame only (never a planning budget).
    pub(super) stop_sub_ticks: Option<u64>,
    pub(super) km: &'a Arc<model::Model>,
    pub(super) structure: &'a Arc<structure::Structure>,
    pub(super) active_slot: usize,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) ablation: &'a ablation::AblationOverrides,
    pub(super) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(super) seed: Option<&'a [i64]>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct JobOutput {
    pub(super) job_index: usize,
    pub(super) candidates: Vec<heur::PrimalCandidate>,
    pub(super) heur_delta: scheduler::SchedulerDelta,
    pub(super) spent_sub_ticks: u64,
    pub(super) sub_mip_sub_ticks: u64,
    pub(super) heur_lp_sub_ticks: u64,
    pub(super) clock_delta: clock::ClockDelta,
    pub(super) seed: Option<Vec<i64>>,
}

/// Scheduler state, metrics, and work spent, carried through the stages of one pre-LP pipeline.
pub(super) struct PipelineAccounts {
    pub(super) heur_scheduler: scheduler::HeurScheduler,
    pub(super) heur_manager: manager::HeurManager,
    /// Pipeline work so far, read by the manager's call intervals.
    pub(super) gate_clk: clock::DetClock,
    pub(super) heur_delta: scheduler::SchedulerDelta,
    pub(super) delta: metrics::MetricsDelta,
    pub(super) spent_sub_ticks: u64,
}

impl PipelineAccounts {
    pub(super) fn new(
        mip_policy: &policy::MipPolicy,
        ablation: &ablation::AblationOverrides,
    ) -> Self {
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        heur_scheduler.set_ablation_overrides(ablation.clone());
        Self {
            heur_scheduler,
            heur_manager: manager::HeurManager::from_heur_policy(&mip_policy.heur),
            gate_clk: clock::DetClock::new(
                clock::WorkerId::MAIN,
                mip_policy.execution.family_weights(),
            ),
            heur_delta: scheduler::SchedulerDelta::new(),
            delta: metrics::MetricsDelta::new(),
            spent_sub_ticks: 0,
        }
    }
}

/// Charges one finished job to the scheduler, metrics, global clock, and pipeline total, keeps
/// the first new seed in canonical job order, and returns its candidates ranked by objective.
pub(super) fn absorb_job(
    job_out: JobOutput,
    stage_seed: Option<&[i64]>,
    accounts: &mut PipelineAccounts,
    stage_out_seed: &mut Option<Arc<[i64]>>,
    global_clock: &mut clock::GlobalClock,
) -> Vec<heur::PrimalCandidate> {
    let delta = &mut accounts.delta;
    global_clock.merge_deltas([job_out.clock_delta]);
    accounts.gate_clk.charge_sub_ticks(job_out.spent_sub_ticks);
    accounts.spent_sub_ticks = accounts
        .spent_sub_ticks
        .saturating_add(job_out.spent_sub_ticks);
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
    accounts.heur_scheduler.merge_delta(&job_out.heur_delta);
    accounts.heur_delta.merge(&job_out.heur_delta);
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
