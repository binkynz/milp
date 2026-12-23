//! Deterministic clock flushing and diagnostic drain helpers for [`super::Dual`].

use milp_core::clock;

use crate::basis::{self as shared_basis, lifecycle};
use crate::counter::{self, diagnostics as counter_diag};

impl super::Dual {
    fn take_clock_work_deltas(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter::touched::ClockWorkDeltas {
        let mut deltas = basis.take_clock_work_deltas();
        let (dse_update, refresh, devex) = self.pricing.take_clock_work_deltas();
        deltas.dse_update = dse_update;
        deltas.refresh = refresh;
        deltas.devex = devex;
        deltas.chuzc = self.step.ratio.take_clock_work_deltas();
        let (primal_update, dual_update) = self.telemetry.trace.take_clock_work_deltas();
        deltas.primal_update = primal_update;
        deltas.dual_update = dual_update;
        deltas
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
        self.telemetry.unscaled.drain_into(&mut diagnostics);
        diagnostics
    }

    pub(crate) fn flush_touched_to_clock(
        &mut self,
        basis: &mut shared_basis::Basis,
        clock: &mut clock::DetClock,
    ) {
        basis.settle_copied(clock);
        let mut raw = basis.take_touched();
        raw.linear.chuzr = self.pricing.take_examined();
        let deltas = self.take_clock_work_deltas(basis);
        let priced = lifecycle::Priced {
            engine: raw.linear.chuzr,
            ..lifecycle::Priced::default()
        };
        self.clocked.flush(raw, deltas, priced, clock);
    }

    pub(crate) fn take_touched(&mut self, basis: &mut shared_basis::Basis) -> counter::Touched {
        let mut raw = basis.take_touched();
        raw.linear.chuzr = self.pricing.take_examined();
        self.clocked.take_touched(raw)
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let work = std::mem::take(&mut self.clocked.work);
        let mut diagnostics = self.drain_cycle_diagnostics(basis);
        work.apply_to_diagnostics(&mut diagnostics);
        diagnostics.retried = self.telemetry.retried;
        self.telemetry.retried = counter_diag::Retried::default();
        diagnostics
    }
}
