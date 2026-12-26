//! Internal state sub-structs grouped by borrow cadence for [`super::EdgeWeights`].

use milp_core::index;

use crate::sparse::bitmap;
use crate::{crossover, slot};

/// Whether edge weights are synchronized with the current basis factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WeightReset {
    Clean,
    Pending,
}

/// Whether Devex remains eligible under adaptive [`super::PricingArm`] crossover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DevexEligibility {
    Allowed,
    Barred,
}

/// Whether a pending Devex stall/degrade recall awaits verification from Steepest Edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecallCheck {
    Idle,
    AwaitingSteepestProof,
}

/// Baseline non-degenerate progress rate accumulated while running Steepest Edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProgressBaseline {
    pub(super) work: u64,
    pub(super) non_degenerate: u64,
    pub(super) pivots: u64,
}

impl ProgressBaseline {
    pub(super) fn record(&mut self, work: u64, non_degenerate: u32, pivots: u32) {
        if self.pivots >= 128 {
            self.decay();
        }
        self.work = self.work.saturating_add(work);
        self.non_degenerate = self
            .non_degenerate
            .saturating_add(u64::from(non_degenerate));
        self.pivots = self.pivots.saturating_add(u64::from(pivots));
    }

    pub(super) fn decay(&mut self) {
        self.work /= 2;
        self.non_degenerate /= 2;
        self.pivots /= 2;
    }

    pub(super) fn progress(&self) -> crossover::Progress {
        crossover::Progress {
            work: u128::from(self.work),
            non_degenerate: u128::from(self.non_degenerate),
            pivots: u128::from(self.pivots),
        }
    }
}

/// Work and sparsity counters gathered over one refactorisation / step interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IntervalStats {
    pub(super) pivots: u32,
    pub(super) non_degenerate: u32,
    pub(super) work: u64,
    pub(super) tau_work: u64,
    pub(super) tau_nnz: u64,
    pub(super) rest_nnz: u64,
    pub(super) alpha_nnz: u64,
}

impl IntervalStats {
    /// Whether the secondary `tau` solves dominate the interval, by dense fill or by their share
    /// of the work.
    pub(super) fn tau_heavy(&self, rows: u32) -> bool {
        let row_budget = u64::from(self.pivots).saturating_mul(u64::from(rows));
        let dense_qualifies = self.tau_nnz > self.rest_nnz
            && self.tau_work.saturating_mul(2) >= self.work
            && self.alpha_nnz.saturating_mul(4) >= row_budget
            && self
                .tau_nnz
                .saturating_add(self.alpha_nnz)
                .saturating_mul(2)
                >= row_budget
            && self.tau_work >= row_budget;
        let edge_dominated = self.tau_work > 0
            && self.tau_work.saturating_mul(4) >= self.work.saturating_mul(3)
            && self.tau_nnz > self.rest_nnz
            && self.tau_work >= row_budget;
        self.pivots >= 32 && (dense_qualifies || edge_dominated)
    }

    pub(super) fn observation(&self) -> crossover::Observation {
        crossover::Observation {
            work: self.work,
            steps: self.pivots.max(1),
        }
    }

    pub(super) fn progress(&self) -> crossover::Progress {
        crossover::Progress {
            work: u128::from(self.work),
            non_degenerate: u128::from(self.non_degenerate),
            pivots: u128::from(self.pivots),
        }
    }
}

/// Adaptive Steepest Edge / Devex crossover controller and recall backoff state.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CrossoverState {
    pub(super) crossover: crossover::Crossover<super::PricingArm>,
    pub(super) interval: IntervalStats,
    pub(super) pse_baseline: ProgressBaseline,
    pub(super) tau_heavy_streak: u32,
    pub(super) devex_stall_streak: u32,
    pub(super) devex_degrade_streak: u32,
    pub(super) stall_recalls: u8,
    pub(super) recall_backoff: u8,
    pub(super) recall_check: RecallCheck,
    pub(super) devex_eligibility: DevexEligibility,
}

impl CrossoverState {
    pub(super) fn new(spec: crossover::Spec, initial: super::PricingArm) -> CrossoverState {
        CrossoverState {
            crossover: crossover::Crossover::new(spec, initial),
            interval: IntervalStats::default(),
            pse_baseline: ProgressBaseline::default(),
            tau_heavy_streak: 0,
            devex_stall_streak: 0,
            devex_degrade_streak: 0,
            stall_recalls: 0,
            recall_backoff: 0,
            recall_check: RecallCheck::Idle,
            devex_eligibility: DevexEligibility::Allowed,
        }
    }
}

/// Column edge-weight vector, Devex reference bitmap, reset flag, and PSE update scratch.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct WeightBuffers {
    pub(super) weights: index::Vec<slot::Var, f64>,
    pub(super) ref_set: bitmap::Bitmap,
    pub(super) pending_reset: WeightReset,
    pub(super) scratch_v: Vec<(slot::Var, f64)>,
}

/// Per-step edge-weight maintenance counters drained into session telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WeightStats {
    pub(super) update_ops: u64,
    pub(super) devex_resets: u64,
}
