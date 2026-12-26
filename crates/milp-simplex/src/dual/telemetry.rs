//! Deterministic clock flushing and diagnostic drain helpers for [`super::Dual`].

use milp_core::clock;

use crate::basis::{self as shared_basis, unscaled};
use crate::counter::{self, delta, diagnostics as counter_diag};

impl super::Dual {
    fn take_delta(&mut self, basis: &mut shared_basis::Basis) -> delta::WorkDelta {
        let mut delta = basis.take_delta();
        delta.touched.linear.chuzr = self.pricing.take_examined();
        delta.priced.engine = delta.touched.linear.chuzr;

        let steps = &mut delta.steps;
        (steps.dse_update, steps.refresh, steps.devex) = self.pricing.take_clock_work_deltas();
        steps.chuzc = self.step.ratio.take_clock_work_deltas();
        (steps.primal_update, steps.dual_update) = self.telemetry.trace.take_clock_work_deltas();
        delta
    }

    fn drain_cycle_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let mut diagnostics = counter_diag::Diagnostics::default();
        basis.drain_into(&mut diagnostics);
        self.pricing.drain_into(&mut diagnostics);
        self.step.ratio.drain_into(&mut diagnostics);
        self.telemetry.trace.drain_into(&mut diagnostics);
        self.telemetry.tally.drain_into(&mut diagnostics);
        self.telemetry.sample.drain_into(&mut diagnostics);
        // Most drains follow no check, and a comparison is cheaper than merging its histograms.
        if self.telemetry.unscaled != unscaled::Unscaled::default() {
            self.telemetry.unscaled.drain_into(&mut diagnostics);
        }
        diagnostics
    }

    pub(crate) fn flush_touched_to_clock(
        &mut self,
        basis: &mut shared_basis::Basis,
        clock: &mut clock::DetClock,
    ) {
        basis.settle_copied(clock);
        let delta = self.take_delta(basis);
        self.clocked.flush(delta, clock);
    }

    pub(crate) fn take_touched(&mut self, basis: &mut shared_basis::Basis) -> counter::Touched {
        let delta = self.take_delta(basis);
        self.clocked.keep(delta);
        self.clocked.take_touched()
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let mut diagnostics = self.drain_cycle_diagnostics(basis);
        self.clocked.drain_into(&mut diagnostics);
        diagnostics.retried = self.telemetry.retried;
        self.telemetry.retried = counter_diag::Retried::default();
        diagnostics
    }
}
