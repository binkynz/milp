//! Test degenerate pivots against an objective anchored once and advanced by each pivot's gain, measure weight error at hash-picked positions so sampling is unbiased, and hold carried iterates in debug builds to a from-scratch audit.

use crate::counter::{self, diagnostics as counter_diag};
#[cfg(test)]
use crate::dual::fault;
use crate::dual::inverse;
#[cfg(any(test, debug_assertions))]
use crate::dual::recompute;
use crate::engine::{self, settings, tolerance};
use crate::factor::route;
#[cfg(any(test, debug_assertions))]
use crate::index;
use crate::index::Key as _;
#[cfg(any(test, debug_assertions))]
use crate::scale;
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
    ) -> Result<(), engine::InvariantError> {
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
        if gain <= tolerance::DEGENERATE_GAIN * (1.0 + reference.abs()) {
            self.degenerate = self.degenerate.saturating_add(1);
        }
        self.reference = Some(reference + gain);
        Ok(())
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
    sampling: settings::Sampling,
    rows: u32,
    sampled: u64,
    summed: u64,
    error: counter::Histogram,
}

impl Sample {
    pub(crate) fn new(rows: u32, sampling: settings::Sampling) -> Sample {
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
    ) -> Result<(), engine::InvariantError> {
        let (Some(vectors), Some(interval)) = (&mut self.vectors, self.sampling.interval()) else {
            return Ok(());
        };
        if self.rows == 0 || !pivots.is_multiple_of(interval) {
            return Ok(());
        }

        for draw in 0..tolerance::SAMPLE_POSITIONS {
            let hash = partition::SplitMix::mix(tolerance::SAMPLE_SEED ^ pivots ^ draw);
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
            let carried = weights
                .get(position.slot())
                .copied()
                .ok_or(engine::InvariantError {
                    at: "sample::measure",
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
        diagnostics.search.sampled = diagnostics.search.sampled.saturating_add(self.sampled);
        diagnostics.search.sample = diagnostics.search.sample.saturating_add(self.summed);
        diagnostics.trace.sample_error.absorb(&self.error);
        self.sampled = 0;
        self.summed = 0;
        self.error = counter::Histogram::default();
    }
}

// Debug builds hold every iterate trusted without recomputing to a recomputation of their own:
// x_B to a from-scratch solve and d to a fresh y, both within the feasibility tolerances
// relative to their size, and x and y to the residual checks a rebuild runs. Its solves leave no
// trace in the work counters or the route averages, so debug and release count the same work.
#[cfg(any(test, debug_assertions))]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Audit {
    rows: scattered::Scattered<slot::Row>,
    solved: scattered::Scattered<slot::Position>,
    positions: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
}

#[cfg(any(test, debug_assertions))]
impl Audit {
    pub(crate) fn new(rows: u32) -> Audit {
        Audit {
            rows: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
        }
    }

    pub(crate) fn carried(
        &mut self,
        inverse: &mut inverse::Inverse,
        recompute: &mut recompute::Recompute,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerances: &tolerance::Tolerances,
    ) -> Result<(), engine::InvariantError> {
        #[cfg(test)]
        if inverse.corruption() == fault::Corruption::Injected {
            return Ok(());
        }

        self.primal(inverse, scaling, state, tolerances.feasibility.primal)?;

        let primal = recompute.unobserved(|recompute| {
            recompute.primal_residual(scaling, state, tolerances.acceptance.residual)
        })?;
        let dual = Audit::dual_residual(scaling, state, tolerances.acceptance.residual)?;
        if primal.and(dual) != recompute::Residual::Within {
            return Err(engine::InvariantError {
                at: "audit::carried residual",
            });
        }

        // Costs rescaled to a lower objective exponent are 2^(activated − exponent) times larger,
        // and so is the rounding the carried d holds; on every other solve the factor is 1.
        let costs = state.costs();
        let widened = scale::Scaling::power(costs.activated().saturating_sub(costs.exponent()));
        self.duals(
            inverse,
            scaling,
            state,
            tolerances.feasibility.dual * widened,
        )
    }

    fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), engine::InvariantError> {
        let drifted = engine::InvariantError {
            at: "audit::primal",
        };

        self.rows.clear();
        let mut largest: f64 = 0.0;
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let value = state.primal().value(var)?;
            largest = recompute::Recompute::larger(largest, value);
            if value != 0.0 {
                scaling.add_column(var, -value, &mut self.rows)?;
            }
        }
        self.rows.tidy();
        let (rows, solved) = (&self.rows, &mut self.solved);
        inverse.unobserved(|inverse| inverse.ftran(rows, solved, route::Purpose::Primal))?;
        self.rows.clear();

        let bound = largest * scaling.largest();
        for (position, var) in state.partition().positions() {
            let fresh = self.solved.value(position).ok_or(drifted)?;
            let carried = state.primal().value(var)?;
            if recompute::Residual::of(
                (fresh - carried).abs(),
                tolerance * (1.0 + fresh.abs() + bound),
            ) != recompute::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), engine::InvariantError> {
        let drifted = engine::InvariantError { at: "audit::duals" };

        self.positions.clear();
        let mut largest_cost: f64 = 0.0;
        for (position, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest_cost = recompute::Recompute::larger(largest_cost, cost);
            if cost != 0.0 {
                self.positions
                    .add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.positions.tidy();
        let (positions, duals) = (&self.positions, &mut self.duals);
        inverse.unobserved(|inverse| inverse.btran(positions, duals, route::Purpose::Dual))?;
        self.positions.clear();

        let mut fresh = index::Vec::new();
        fresh.fill(state.partition().rows(), 0.0);
        for (row, value) in self.duals.entries() {
            if !value.is_finite() {
                return Err(drifted);
            }
            *fresh.get_mut(row).ok_or(drifted)? = value;
        }
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let cost = state.costs().working(var)?;
            let mut dot = 0.0;
            let mut abs_dot = 0.0;
            for (row, value) in scaling.entries(var)? {
                let y = fresh.get(row).copied().ok_or(drifted)?;
                let term = value * y;
                dot += term;
                abs_dot += term.abs();
            }
            let d = cost - dot;
            let carried = state.price().reduced(var)?;
            let scale = recompute::Recompute::larger(
                recompute::Recompute::larger(largest_cost, cost),
                abs_dot,
            );
            if recompute::Residual::of((d - carried).abs(), tolerance * (1.0 + d.abs() + scale))
                != recompute::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    // ‖B⁻ᵀc_B − y‖ through the basics' reduced costs, which are zero in exact arithmetic,
    // against the scale of the working costs.
    fn dual_residual(
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<recompute::Residual, engine::InvariantError> {
        let mut residual: f64 = 0.0;
        let mut largest: f64 = 0.0;

        for (_, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest = recompute::Recompute::larger(largest, cost);
            residual =
                recompute::Recompute::larger(residual, cost - scaling.dot(var, state.price().y())?);
        }
        Ok(recompute::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }
}

// Scratch vectors reserved for unbiased exact-weight sampling.
#[derive(Clone, Debug, PartialEq)]
struct SampleVectors {
    unit: scattered::Scattered<slot::Position>,
    rho: scattered::Scattered<slot::Row>,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::dual::{inverse, recompute, trace};
    use crate::engine::{self, settings, tolerance};
    use crate::index::Key as _;
    use crate::model::{
        row, {builder, fixture},
    };
    use crate::sparse::scattered;
    use crate::{bound, slot, solve};

    // ±2^40 coefficients cancelling down to O(1) leave O(2^40 * eps) rounding difference between
    // a carried iterate and a fresh solve: Audit::carried must allow for the cancelled magnitude
    // in both primal and dual checks rather than failing against the small post-cancellation O(1)
    // residual alone.
    #[test]
    fn carried_audit_allows_cancellation_from_large_coefficients_and_costs() {
        let big = 1_i64 << 40;
        let a_x = 7_i64 << 20;
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let y = build.column(fixture::bounds(0, 2)).unwrap();
        let z = build.column(fixture::bounds(0, 2)).unwrap();
        let w = build.column(fixture::bounds(0, 10)).unwrap();
        let u = build.column(fixture::bounds(0, 2)).unwrap();
        build
            .row(
                fixture::terms([(x, a_x), (y, big), (z, -big + 3)]),
                row::Range::Equal(a_x + 3),
            )
            .unwrap();
        build
            .row(fixture::terms([(w, 7), (u, 7)]), row::Range::Equal(21))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([
                (x, 1_i64 << 20),
                (y, big),
                (z, big),
                (w, big),
                (u, big - (1_i64 << 24)),
            ]))
            .unwrap();
        let model = Arc::new(build.build());

        let mut engine = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
        let request = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(1_000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let _ = engine.tighten(y, bound::Side::Lower, 1).unwrap();
        let _ = engine.tighten(z, bound::Side::Lower, 1).unwrap();
        let before = engine.counters();
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(engine.counters().search.carried_acceptances > before.search.carried_acceptances);

        // Now verify Audit::carried directly when carried x_B and carried d differ from fresh by
        // the exact O(2^40 * eps) rounding that separate ±2^40 updates produce.
        let scaling = engine.scaling();
        let mut state = engine.state().clone();
        let mut inverse = inverse::Inverse::new(
            scaling,
            &tolerance::Tolerances::default().pivoting,
            (
                settings::Hypersparsity::Off,
                settings::Settings::default().dual.refactor,
            ),
        );
        inverse.refactor(&mut state, scaling, None).unwrap();
        let mut recompute = recompute::Recompute::new(scaling.rows());
        let tolerances = tolerance::Tolerances::default();
        recompute
            .check(&mut inverse, scaling, &mut state, &tolerances)
            .unwrap();

        let x_var = slot::Var::from_slot(0);
        let u_var = slot::Var::from_slot(4);
        let pos = match state.partition().status(x_var).unwrap() {
            crate::state::partition::Status::Basic(pos) => pos,
            other => panic!("expected x basic, got {other:?}"),
        };
        let fresh_x = state.primal().value(x_var).unwrap();
        let fresh_u_d = state.price().reduced(u_var).unwrap();
        // Both drifts exceed unscaled `tolerance * (1 + |value|)` (≈ 2e-7 for x and 1.02e-7 for
        // d_u) while staying within the cancellation-scaled bounds (≈ 2.69e-4 for x via
        // `largest * scaling.largest() = 5.25 * 512`, and ≈ 1.025e-4 for d_u via `scale = 1024`).
        let primal_drift = 5e-5;
        let dual_drift = 2e-5;
        let load_x = |state: &mut crate::state::State, delta: f64| {
            let mut drifted_x = scattered::Scattered::new(scaling.rows());
            for (position, var) in state.partition().positions() {
                let value = if position == pos {
                    fresh_x + delta
                } else {
                    state.primal().value(var).unwrap()
                };
                drifted_x
                    .add(position, value, scattered::Mode::Sparse)
                    .unwrap();
            }
            state.load_basics(&drifted_x).unwrap();
        };
        load_x(&mut state, primal_drift);
        state.set_reduced(u_var, fresh_u_d + dual_drift).unwrap();

        let mut audit = trace::Audit::new(scaling.rows());
        audit
            .carried(&mut inverse, &mut recompute, scaling, &state, &tolerances)
            .unwrap();

        // Drift past the dual cancellation bound (1.025e-4) must still be rejected even when
        // smaller than |d_u| = 0.015625.
        state.set_reduced(u_var, fresh_u_d + 5e-4).unwrap();
        assert_eq!(
            audit.carried(&mut inverse, &mut recompute, scaling, &state, &tolerances),
            Err(crate::engine::InvariantError { at: "audit::duals" })
        );

        // Drift past the primal cancellation bound (2.69e-4) must still be rejected.
        state.set_reduced(u_var, fresh_u_d).unwrap();
        load_x(&mut state, 1e-3);
        assert_eq!(
            audit.carried(&mut inverse, &mut recompute, scaling, &state, &tolerances),
            Err(crate::engine::InvariantError {
                at: "audit::primal"
            })
        );
    }
}
