//! Predictor-corrector iterations on the homogeneous self-dual embedding.
//!
//! With `w` the slack of each capped column and `v` its multiplier, the embedding seeks
//! a nonzero solution of
//!
//! ```text
//! A x - b tau                       = 0
//! x[capped] + w - u tau             = 0
//! A^T y + z - v[capped] - c tau     = 0
//! b^T y - u^T v - c^T x - kappa     = 0,     x, w, z, v, tau, kappa >= 0
//! ```
//!
//! A limit with `tau > 0` yields an optimal pair; one with `kappa > 0` proves primal or
//! dual infeasibility. Each iteration factors the normal equations once and solves for an
//! affine predictor and a centered second-order corrector with split primal/dual step
//! lengths and relaxable diagonal regularization.
//!
//! Submodules:
//! - `space`: iterate, split step lengths, residuals, targets, and Newton containers.
//! - `step`: Mehrotra predictor-corrector directions and condensed solves.
//! - `terminate`: residual evaluation and optimality/infeasibility checks.
//!
//! References: X. Xu, P.-F. Hung, and Y. Ye (1996), "A simplified homogeneous and
//! self-dual linear programming algorithm and its implementation", *Annals of Operations
//! Research*; S. Mehrotra (1992), "On the implementation of a primal-dual interior point
//! method", *SIAM Journal on Optimization*.

mod space;
mod step;
mod terminate;

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use self::space::{Iterate, Progress, Residuals, Search, StepLengths};
use super::BarrierOutcome;
use super::cholesky::NormalFactor;
use super::ordering::Elimination;
use super::standard::{StandardForm, StdCol};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::error::{Error, Stage};
use crate::policy::Numerics;

/// Iterations after which the solve reports a numerical limit.
const MAX_ITERATIONS: u32 = 200;

/// Consecutive tiny steps after which the solve reports a numerical limit.
const MAX_STALLS: u32 = 5;

/// Step length below which an iteration counts as stalled.
const STALL_STEP: f64 = 1e-6;

/// Corrector steps shorter than this are retried with stronger centering.
const SHORT_STEP: f64 = 0.1;

/// Centering weight of the retry after a short corrector step.
const RECENTER: f64 = 0.5;

/// Fraction of the distance to the boundary taken by each step.
const BOUNDARY_FRACTION: f64 = 0.9995;

/// Starting (and relaxed floor) relative diagonal shift of the normal equations.
const BASE_REGULARIZATION: f64 = 1e-12;

/// Largest relative diagonal shift of the normal equations.
const MAX_REGULARIZATION: f64 = 1e-6;

/// Growth of the diagonal shift after a factorization or direction failure.
const REGULARIZATION_GROWTH: f64 = 100.0;

/// Relaxation factor applied after consecutive clean steps.
const REGULARIZATION_RELAX: f64 = 0.1;

/// Consecutive clean steps required before relaxing regularization back toward baseline.
const CLEAN_STEPS_TO_RELAX: u32 = 2;

/// A full step may leave at most this multiple of the current residual.
const HARM_FACTOR: f64 = 2.0;

/// Residual size below which directions are never considered harmful.
const HARMLESS_ERROR: f64 = 1e-6;

/// Shift added to the inverse column weights, which caps the weights themselves.
const PRIMAL_REGULARIZATION: f64 = 1e-14;

/// Relative residual a ray must reach to prove infeasibility.
const RAY_TOL: f64 = 1e-9;

/// `kappa` must exceed `tau` by this factor before a ray is trusted.
const RAY_RATIO: f64 = 1e3;

/// Largest number of refinement solves per Newton direction.
const MAX_REFINEMENTS: u32 = 3;

/// Newton error, relative to the residual being removed, at which refinement stops.
const REFINE_TOL: f64 = 1e-4;

/// Newton error that is always accepted.
const REFINE_FLOOR: f64 = 1e-14;

/// Factor by which the target is tightened below the policy tolerances.
const TARGET_MARGIN: f64 = 0.1;

/// Immutable problem data, scaling norms, and per-sweep cost accounting.
#[derive(Debug)]
struct BarrierContext<'a> {
    view: WorkingView<'a>,
    numerics: &'a Numerics,
    form: &'a StandardForm<'a>,
    rhs_scale: f64,
    cost_scale: f64,
    scan_ops: Ops,
}

/// Mutable interior-point iterate, normal-equation factor, weights, and shift.
#[derive(Debug)]
struct BarrierState {
    factor: NormalFactor,
    point: Iterate,
    /// Column weights `1 / (z / x + v / w)`.
    weights: IndexVec<StdCol, f64>,
    /// Relative diagonal shift of the normal equations.
    regularization: f64,
    /// Consecutive clean steps completed at the current regularization.
    clean_steps: u32,
}

/// Interior-point iteration state.
#[derive(Debug)]
pub(crate) struct Engine<'a> {
    ctx: BarrierContext<'a>,
    state: BarrierState,
}

impl<'a> Engine<'a> {
    /// Orders and analyzes the normal equations and sets the unit starting point.
    ///
    /// Breaks with the stop condition that fired during the analysis, if any.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on inconsistent standard-form tables.
    pub(crate) fn new(
        view: WorkingView<'a>,
        numerics: &'a Numerics,
        form: &'a StandardForm<'a>,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, Engine<'a>>, Error> {
        let order = match Elimination::minimum_degree(form.matrix(), control)? {
            ControlFlow::Continue(order) => order,
            ControlFlow::Break(stop) => return Ok(ControlFlow::Break(stop)),
        };
        let factor = match NormalFactor::analyze(form, order, control)? {
            ControlFlow::Continue(factor) => factor,
            ControlFlow::Break(stop) => return Ok(ControlFlow::Break(stop)),
        };
        let cols = form.col_count();
        let caps = form.caps().len();
        let entries = form
            .matrix()
            .nnz()
            .saturating_add(cols)
            .saturating_add(caps);
        Ok(ControlFlow::Continue(Engine {
            ctx: BarrierContext {
                view,
                numerics,
                form,
                rhs_scale: 1.0 + form.rhs().norm_inf(),
                cost_scale: 1.0 + form.costs().norm_inf(),
                scan_ops: Ops::new(usize_to_u64(entries.saturating_mul(2))),
            },
            state: BarrierState {
                factor,
                point: Iterate {
                    x: IndexVec::constant(cols, 1.0),
                    z: IndexVec::constant(cols, 1.0),
                    cap_slack: IndexVec::constant(caps, 1.0),
                    cap_dual: IndexVec::constant(caps, 1.0),
                    y: IndexVec::constant(form.row_count(), 0.0),
                    tau: 1.0,
                    kappa: 1.0,
                },
                weights: IndexVec::constant(cols, 1.0),
                regularization: BASE_REGULARIZATION,
                clean_steps: 0,
            },
        }))
    }

    /// Iterates until a terminal status, a stop condition, or numerical breakdown.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] on non-finite linear algebra, or
    /// [`Error::DimensionMismatch`] on inconsistent tables.
    pub(crate) fn run(mut self, control: &mut RunControl<'_>) -> Result<BarrierOutcome, Error> {
        let mut stalls = 0_u32;
        for _ in 0..MAX_ITERATIONS {
            if let Some(stop) = control.stop_reason() {
                return Ok(BarrierOutcome::Stopped(stop));
            }
            let residuals = self.residuals(&self.state.point)?;
            let _ = control.record(CounterFamily::Scan, self.ctx.scan_ops);
            if !residuals.norm().is_finite() {
                return Ok(BarrierOutcome::NumericalLimit);
            }
            if let Some(outcome) = self.classify(&residuals)? {
                return Ok(outcome);
            }
            control.record_iteration();
            self.update_weights()?;
            let (dir, steps) = match self.solve_step(&residuals, control)? {
                Progress::Step(dir, steps) => (dir, steps),
                Progress::Stopped(stop) => return Ok(BarrierOutcome::Stopped(stop)),
                Progress::Breakdown => return Ok(BarrierOutcome::NumericalLimit),
            };
            let min_step = steps.min();
            if min_step.total_cmp(&STALL_STEP).is_lt() {
                stalls += 1;
                if stalls >= MAX_STALLS {
                    return Ok(BarrierOutcome::NumericalLimit);
                }
            } else {
                stalls = 0;
            }
            self.state.point.advance(steps, &dir)?;
            self.update_regularization_after_step(min_step);
        }
        Ok(BarrierOutcome::NumericalLimit)
    }

    /// Relaxes regularization gently back toward [`BASE_REGULARIZATION`] after clean steps.
    fn update_regularization_after_step(&mut self, min_step: f64) {
        if min_step.total_cmp(&SHORT_STEP).is_lt() {
            self.state.clean_steps = 0;
            return;
        }
        if self
            .state
            .regularization
            .total_cmp(&BASE_REGULARIZATION)
            .is_le()
        {
            self.state.clean_steps = 0;
            return;
        }
        self.state.clean_steps = self.state.clean_steps.saturating_add(1);
        if self.state.clean_steps >= CLEAN_STEPS_TO_RELAX {
            self.state.clean_steps = 0;
            self.state.regularization = f64_max(
                self.state.regularization * REGULARIZATION_RELAX,
                BASE_REGULARIZATION,
            );
        }
    }

    /// Factors the normal equations and computes one damped split step, escalating
    /// regularization only when factorization or the resulting direction fails.
    fn solve_step(
        &mut self,
        residuals: &Residuals,
        control: &mut RunControl<'_>,
    ) -> Result<Progress, Error> {
        loop {
            let is_strongest = self
                .state
                .regularization
                .total_cmp(&MAX_REGULARIZATION)
                .is_ge();
            match self.attempt_step(residuals, is_strongest, control) {
                Ok(Progress::Breakdown) | Err(Error::NumericalFailure { .. }) => {
                    if is_strongest {
                        return Ok(Progress::Breakdown);
                    }
                }
                other => return other,
            }
            self.state.clean_steps = 0;
            self.state.regularization = f64_min(
                self.state.regularization * REGULARIZATION_GROWTH,
                MAX_REGULARIZATION,
            );
        }
    }

    /// Computes one damped split step at the current regularization.
    fn attempt_step(
        &mut self,
        residuals: &Residuals,
        is_strongest: bool,
        control: &mut RunControl<'_>,
    ) -> Result<Progress, Error> {
        let interrupt = self.state.factor.factorize(
            self.ctx.form,
            &self.state.weights,
            self.state.regularization,
            control,
        )?;
        if let Some(stop) = interrupt {
            return Ok(Progress::Stopped(stop));
        }
        let column = self.tau_column(control)?;
        let Search { dir, steps, eta } = self.search_direction(residuals, &column, control)?;
        if let Some(stop) = control.stop_reason() {
            return Ok(Progress::Stopped(stop));
        }
        let error = self.newton_error(residuals, &dir, eta)?.norm();
        if !steps.is_finite() || !error.is_finite() || !dir.is_finite() {
            return Ok(Progress::Breakdown);
        }
        let limit = HARM_FACTOR * f64_max(residuals.norm(), HARMLESS_ERROR);
        if !is_strongest && error.total_cmp(&limit).is_gt() {
            return Ok(Progress::Breakdown);
        }
        let safe_steps = self.safeguard_split_steps(&dir, steps, limit)?;
        Ok(Progress::Step(Box::new(dir), safe_steps))
    }

    /// Falls back to equal step lengths if differing `alpha_p` and `alpha_d` inject a
    /// harmful residual perturbation through the shared `tau` variable.
    fn safeguard_split_steps(
        &self,
        dir: &Iterate,
        steps: StepLengths,
        limit: f64,
    ) -> Result<StepLengths, Error> {
        if steps.primal.total_cmp(&steps.dual).is_eq() {
            return Ok(steps);
        }
        let mut trial = self.state.point.clone();
        trial.advance(steps, dir)?;
        let trial_norm = self.residuals(&trial)?.norm();
        if trial_norm.is_finite() && trial_norm.total_cmp(&limit).is_le() {
            Ok(steps)
        } else {
            Ok(StepLengths::uniform(steps.min()))
        }
    }

    /// Returns `value` when it is safe to divide by, that is finite and positive.
    fn divisor(value: f64) -> Result<f64, Error> {
        if value.is_finite() && value.total_cmp(&0.0).is_gt() {
            Ok(value)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::BarrierDivisor,
            })
        }
    }
}

#[cfg(test)]
mod tests;
