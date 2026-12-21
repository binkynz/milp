//! Pre-LP job descriptor, request, and output records shared across sequential and parallel
//! execution of `BeforeLpGate`.

use std::sync::Arc;

use milp_core::clock;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{model, structure};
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

/// Charges one finished job to the scheduler, metrics, global clock, and pipeline total, keeps
/// the first new seed in canonical job order, and returns its candidates ranked by objective.
pub(super) fn absorb_job(
    job_out: JobOutput,
    stage_seed: Option<&[i64]>,
    accounting: (
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut milp_model::kernel::metrics::MetricsDelta,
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
        milp_model::kernel::metrics::Phase::RootHeuristics,
        job_out.spent_sub_ticks.saturating_sub(sub_mip),
    );
    if sub_mip > 0 {
        delta.add_phase_sub_ticks(milp_model::kernel::metrics::Phase::SubMip, sub_mip);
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
