//! Deterministic clock flushing and diagnostic drain helpers for [`super::Dual`].

use milp_core::clock;

use crate::basis as shared_basis;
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
        self.clocked_touched.absorb(raw);
        self.clocked_work.absorb(deltas);

        let engine_ops = raw
            .solves()
            .saturating_add(raw.linear.chuzr)
            .saturating_add(raw.linear.kernel)
            .saturating_add(raw.passes.recomputed);
        if engine_ops > 0 {
            clock.record(clock::CounterFamily::Engine, engine_ops);
        }

        let factor_ops = deltas.factor_ops();
        if factor_ops > 0 {
            clock.record(clock::CounterFamily::Factorisation, factor_ops);
        }

        let update_ops = deltas.update_ops();
        if update_ops > 0 {
            clock.record(clock::CounterFamily::Update, update_ops);
        }
    }

    pub(crate) fn take_touched(&mut self, basis: &mut shared_basis::Basis) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked_touched);
        let mut raw = basis.take_touched();
        raw.linear.chuzr = self.pricing.take_examined();
        out.absorb(raw);
        out
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let work = std::mem::take(&mut self.clocked_work);
        let mut diagnostics = self.drain_cycle_diagnostics(basis);
        work.apply_to_diagnostics(&mut diagnostics);
        diagnostics.retried = self.telemetry.retried;
        self.telemetry.retried = counter_diag::Retried::default();
        diagnostics
    }
}
