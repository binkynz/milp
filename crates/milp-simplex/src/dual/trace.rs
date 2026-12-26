//! Test degenerate pivots against an objective anchored once and advanced by each pivot's gain,
//! measure weight error at hash-picked positions so sampling is unbiased, and hold carried iterates
//! in debug builds to a from-scratch audit.

use milp_core::index::Key as _;

use crate::basis::inverse;
use crate::counter::{self, diagnostics as counter_diag};
use crate::factor::route;
use crate::policy;
use crate::slot;
use crate::sparse::scattered;
use crate::state::{self, partition};

// Diagnostics of the pivots themselves: the work of the x_B and d updates, a digest of the path,
// and how many pivots barely moved the dual objective. The objective that test compares with is
// anchored by one pass at a solve's first pivot and after any change of perturbation, and
// advanced by each pivot's gain in between, so no pass is added per pivot. A measurement only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Trace {
    primal_update: u64,
    dual_update: u64,
    anchor: u64,
    degenerate: u64,
    path: u64,
    reference: Option<f64>,
}

impl Trace {
    pub(crate) fn new() -> Trace {
        Trace {
            primal_update: 0,
            dual_update: 0,
            anchor: 0,
            degenerate: 0,
            path: 0xcbf2_9ce4_8422_2325,
            reference: None,
        }
    }

    pub(crate) fn reference_abs(&self) -> f64 {
        self.reference.map_or(0.0, f64::abs)
    }

    // A new solve, or new working costs: the next pivot anchors again.
    pub(crate) fn rebase(&mut self) {
        self.reference = None;
    }

    pub(crate) fn updated(&mut self, primal: usize, dual: usize) {
        let count = |entries: usize| u64::try_from(entries).unwrap_or(u64::MAX);
        self.primal_update = self.primal_update.saturating_add(count(primal));
        self.dual_update = self.dual_update.saturating_add(count(dual));
    }

    pub(crate) fn pivoted(
        &mut self,
        state: &state::State,
        (position, leaving, entering): (slot::Position, slot::Var, slot::Var),
        step: f64,
        gain: f64,
    ) -> Result<(), crate::session::InvariantError> {
        for value in [
            position.slot() as u64,
            leaving.slot() as u64,
            entering.slot() as u64,
            step.to_bits(),
        ] {
            self.path = partition::SplitMix::mix(self.path ^ value);
        }

        let reference = match self.reference {
            Some(reference) => reference,
            None => {
                let (objective, pass) = state.working_objective()?;
                self.anchor = self.anchor.saturating_add(pass.count());
                objective
            }
        };
        if gain <= policy::DEGENERATE_GAIN * (1.0 + reference.abs()) {
            self.degenerate = self.degenerate.saturating_add(1);
        }
        self.reference = Some(reference + gain);
        Ok(())
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64) {
        (
            std::mem::take(&mut self.primal_update),
            std::mem::take(&mut self.dual_update),
        )
    }

    // The path digest runs on; the counts start again.
    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut diagnostics.algebra.primal_update, self.primal_update);
        add(&mut diagnostics.algebra.dual_update, self.dual_update);
        add(&mut diagnostics.algebra.anchor, self.anchor);
        add(&mut diagnostics.algebra.degenerate_pivots, self.degenerate);
        diagnostics.trace.path = self.path;
        *self = Trace {
            path: self.path,
            reference: self.reference,
            ..Trace::new()
        };
    }
}

// The unbiased weight-error sample: with the sample on, every few pivots the exact weights
// ‖e_pᵀB⁻¹‖² of a few positions a fixed hash picks, against the weights carried there. CHUZR's
// own leaving rows favour rows whose weight is too small, so their errors alone are biased. The
// solves go into vectors of the sample's own, under a purpose of their own, so nothing the
// pivots read or route by moves; their work is diagnostic, and nothing is charged to the budget.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    vectors: Option<SampleVectors>,
    sampling: policy::Sampling,
    rows: u32,
    sampled: u64,
    summed: u64,
    error: counter::Histogram,
}

impl Sample {
    pub(crate) fn new(rows: u32, sampling: policy::Sampling) -> Sample {
        Sample {
            vectors: sampling.interval().map(|_| SampleVectors {
                unit: scattered::Scattered::new(rows),
                rho: scattered::Scattered::new(rows),
            }),
            sampling,
            rows,
            sampled: 0,
            summed: 0,
            error: counter::Histogram::default(),
        }
    }

    pub(crate) fn grow(&mut self, rows: u32) {
        *self = Sample {
            sampled: self.sampled,
            summed: self.summed,
            error: self.error,
            ..Sample::new(rows, self.sampling)
        };
    }

    // After pivot number `pivots`, on a factored basis.
    pub(crate) fn measure(
        &mut self,
        inverse: &mut inverse::Inverse,
        weights: &[f64],
        pivots: u64,
    ) -> Result<(), crate::session::InvariantError> {
        let (Some(vectors), Some(interval)) = (&mut self.vectors, self.sampling.interval()) else {
            return Ok(());
        };
        if self.rows == 0 || !pivots.is_multiple_of(interval) {
            return Ok(());
        }

        for draw in 0..policy::SAMPLE_POSITIONS {
            let hash = partition::SplitMix::mix(policy::SAMPLE_SEED ^ pivots ^ draw);
            let slot = u32::try_from(hash % u64::from(self.rows)).unwrap_or(0);
            let position = slot::Position::from_slot(slot);

            vectors.unit.clear();
            vectors.unit.add(position, 1.0, scattered::Mode::Sparse)?;
            inverse.btran(&vectors.unit, &mut vectors.rho, route::Purpose::Sample)?;
            let exact = vectors
                .rho
                .entries()
                .map(|(_, value)| value * value)
                .sum::<f64>();
            let carried =
                weights
                    .get(position.slot())
                    .copied()
                    .ok_or(crate::session::InvariantError {
                        at: &"sample::measure",
                    })?;

            self.sampled = self.sampled.saturating_add(1);
            self.summed = self
                .summed
                .saturating_add(u64::try_from(vectors.rho.count()).unwrap_or(u64::MAX));
            self.error.record((carried - exact).abs() / exact);
        }
        Ok(())
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        if self.sampled == 0 {
            return;
        }
        diagnostics.search.sampled = diagnostics.search.sampled.saturating_add(self.sampled);
        diagnostics.search.sample = diagnostics.search.sample.saturating_add(self.summed);
        diagnostics.trace.sample_error.absorb(&self.error);
        self.sampled = 0;
        self.summed = 0;
        self.error = counter::Histogram::default();
    }
}

// Scratch vectors reserved for unbiased exact-weight sampling.
#[derive(Clone, Debug, PartialEq)]
struct SampleVectors {
    unit: scattered::Scattered<slot::Position>,
    rho: scattered::Scattered<slot::Row>,
}
