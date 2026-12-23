//! Borrow-cadence state sub-structs owned by [`super::Primal`] and [`super::HeldPrimal`].

use crate::basis::{self, unscaled, verification};
use crate::counter::{self, diagnostics as counter_diag};
use crate::primal;
use crate::primal::long_step;
use crate::primal::perturbation;
use crate::primal::phase;
use crate::primal::pricing;
use crate::primal::ratio;
use crate::primal::stall;
use crate::solve;
use crate::state;

/// Core algorithmic state shared with [`super::HeldPrimal`] checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PrimalCore {
    pub(super) phase: phase::PhaseState,
    pub(super) pricing: pricing::Pricing,
    pub(super) expand: ratio::ExpandState,
    pub(super) perturbation: perturbation::Perturbation,
    pub(super) debt: crate::basis::work::Debt,
}

impl PrimalCore {
    pub(super) fn clone_from_core(&mut self, src: &PrimalCore) {
        self.phase.clone_from(&src.phase);
        self.pricing.clone_from(&src.pricing);
        self.expand = src.expand;
        self.perturbation.clone_from(&src.perturbation);
        self.debt = src.debt;
    }
}

/// Verification, tolerance retry, and deferred-bound state held across checkpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VerifyState {
    pub(super) strictness: verification::Strictness,
    pub(super) refine_attempts: u8,
    pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
    pub(super) retry: verification::Retry,
    pub(super) unscaled: unscaled::Unscaled,
    pub(super) pending_diagnostics: counter_diag::Diagnostics,
    pub(super) held: Option<unscaled::Held>,
}

/// Degeneracy, Bland-burst, and Phase I dual-scale tracking held across checkpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StallState {
    pub(super) bland_remaining: u32,
    pub(super) phase1_dual_scale: f64,
    pub(super) degen_unperturbed_streak: u32,
    pub(super) unperturbed_stall_pivots: u32,
    pub(super) unperturbed_best_obj: f64,
    pub(super) progress: stall::Progress,
    /// Handoffs to phase two in this solve, which no phase change clears.
    pub(super) handoffs: u32,
}

impl StallState {
    pub(super) fn new() -> StallState {
        StallState {
            bland_remaining: 0,
            phase1_dual_scale: 0.5,
            degen_unperturbed_streak: 0,
            unperturbed_stall_pivots: 0,
            unperturbed_best_obj: f64::INFINITY,
            progress: stall::Progress::new(phase::PhaseMode::PhaseII),
            handoffs: 0,
        }
    }

    pub(super) fn reset_phase_counters(&mut self, phase: phase::PhaseMode) {
        self.phase1_dual_scale = 0.5;
        self.degen_unperturbed_streak = 0;
        self.unperturbed_stall_pivots = 0;
        self.unperturbed_best_obj = f64::INFINITY;
        self.progress = stall::Progress::new(phase);
    }
}

/// Per-run scratch, pivot budget, startup stage, and anti-cycling guards omitted from holds.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RunState {
    pub(super) ratio_scratch: long_step::RatioScratch,
    pub(super) budget: basis::work::Budget,
    pub(super) previous_basis_fingerprint: state::partition::Fingerprint,
    pub(super) rebuilds_since_polish: u32,
    pub(super) pivot_rejects: u32,
    pub(super) col_tabu_retried: primal::ColTabuRetry,
    pub(super) populate_stage: primal::PopulateStage,
    pub(super) startup_populate: primal::StartupPopulate,
}

/// Pending clock-attributed touched counters and factor work deltas.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ClockedStats {
    pub(super) touched: counter::Touched,
    pub(super) work: counter::touched::ClockWorkDeltas,
}
