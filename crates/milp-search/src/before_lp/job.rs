//! Pre-LP job descriptor, request, and output records shared across sequential and parallel
//! execution of `BeforeLpGate`.

use std::sync::Arc;

use milp_core::clock;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{model, structure};
use milp_model::{ablation, policy};

use super::PreLpStage;

#[derive(Clone, Copy, Debug)]
pub(super) struct JobSpec {
    pub(super) stage: PreLpStage,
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
