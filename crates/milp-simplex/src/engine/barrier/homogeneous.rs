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
//! affine predictor and a centered second-order corrector.
//!
//! References: X. Xu, P.-F. Hung, and Y. Ye (1996), "A simplified homogeneous and
//! self-dual linear programming algorithm and its implementation", *Annals of Operations
//! Research*; S. Mehrotra (1992), "On the implementation of a primal-dual interior point
//! method", *SIAM Journal on Optimization*.

mod space;

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, u64_to_f64, usize_to_u64};

use self::space::{Condensed, Iterate, Progress, Residuals, Search, Targets, TauColumn};
use super::cholesky::NormalFactor;
use super::ordering::Elimination;
use super::standard::{StandardForm, StdCap, StdCol, StdRow};
use super::{BarrierOutcome, BarrierPoint};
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

/// Initial diagonal shift of the normal equations, relative to each diagonal entry.
const MIN_REGULARIZATION: f64 = 1e-15;

/// Largest relative diagonal shift of the normal equations.
const MAX_REGULARIZATION: f64 = 1e-11;

/// Growth of the diagonal shift after a harmful direction.
const REGULARIZATION_GROWTH: f64 = 100.0;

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
                regularization: MIN_REGULARIZATION,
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
            let (dir, step) = match self.solve_step(&residuals, control)? {
                Progress::Step(dir, step) => (dir, step),
                Progress::Stopped(stop) => return Ok(BarrierOutcome::Stopped(stop)),
                Progress::Breakdown => return Ok(BarrierOutcome::NumericalLimit),
            };
            if step.total_cmp(&STALL_STEP).is_lt() {
                stalls += 1;
                if stalls >= MAX_STALLS {
                    return Ok(BarrierOutcome::NumericalLimit);
                }
            } else {
                stalls = 0;
            }
            self.state.point.advance(step, &dir)?;
        }
        Ok(BarrierOutcome::NumericalLimit)
    }

    /// Factors the normal equations and computes one damped step.
    ///
    /// Dependent rows with contradictory right-hand sides can amplify rounding until the
    /// direction adds more residual than it removes, or until it is not finite at all. The
    /// regularization then grows, and keeps its value for later iterations. At the strongest
    /// regularization a harmful direction is accepted, but a non-finite one never is.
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
            self.state.regularization *= REGULARIZATION_GROWTH;
        }
    }

    /// Computes one damped step at the current regularization.
    ///
    /// Reports [`Progress::Breakdown`] when the direction is unusable, or harmful while
    /// `is_strongest` is `false`.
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
        let Search { dir, step, eta } = self.search_direction(residuals, &column, control)?;
        // A stop cuts refinement short, so the direction must not be used after one.
        if let Some(stop) = control.stop_reason() {
            return Ok(Progress::Stopped(stop));
        }
        let error = self.newton_error(residuals, &dir, eta)?.norm();
        if !step.is_finite() || !error.is_finite() || !dir.is_finite() {
            return Ok(Progress::Breakdown);
        }
        let limit = HARM_FACTOR * f64_max(residuals.norm(), HARMLESS_ERROR);
        if is_strongest || error.total_cmp(&limit).is_le() {
            Ok(Progress::Step(Box::new(dir), step))
        } else {
            Ok(Progress::Breakdown)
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

    /// Predicts, picks the centering weight, corrects, and returns the damped step.
    fn search_direction(
        &self,
        residuals: &Residuals,
        column: &TauColumn,
        control: &mut RunControl<'_>,
    ) -> Result<Search, Error> {
        let mu = self.mean_complementarity()?;
        let affine_targets = self.targets(0.0, None)?;
        let affine = self.direction(residuals, column, &affine_targets, 1.0, control)?;
        let slack = 1.0 - self.state.point.max_step(&affine)?;
        let sigma = slack * slack * slack;

        let targets = self.targets(sigma * mu, Some(&affine))?;
        let mut eta = 1.0 - sigma;
        let mut dir = self.direction(residuals, column, &targets, eta, control)?;
        let mut step = self.state.point.max_step(&dir)?;
        if step.total_cmp(&SHORT_STEP).is_lt() {
            let targets = self.targets(RECENTER * mu, None)?;
            let centered_eta = 1.0 - RECENTER;
            let centered = self.direction(residuals, column, &targets, centered_eta, control)?;
            let centered_step = self.state.point.max_step(&centered)?;
            if centered_step.total_cmp(&step).is_gt() {
                dir = centered;
                step = centered_step;
                eta = centered_eta;
            }
        }
        Ok(Search {
            dir,
            step: BOUNDARY_FRACTION * step,
            eta,
        })
    }

    fn mean_complementarity(&self) -> Result<f64, Error> {
        let pairs = usize_to_u64(self.ctx.form.col_count())
            .saturating_add(usize_to_u64(self.ctx.form.caps().len()))
            .saturating_add(1);
        Ok(self.state.point.complementarity()? / u64_to_f64(pairs))
    }

    /// Evaluates the linear residuals of the embedding at `point`.
    fn residuals(&self, point: &Iterate) -> Result<Residuals, Error> {
        let mut primal = self.ctx.form.mul(&point.x)?;
        for (row, slot) in primal.iter_mut() {
            *slot = *self.ctx.form.rhs().get_checked(row)? * point.tau - *slot;
        }
        let mut dual = self.ctx.form.mul_transpose(&point.y)?;
        for (col, slot) in dual.iter_mut() {
            *slot = *self.ctx.form.costs().get_checked(col)? * point.tau
                - *slot
                - *point.z.get_checked(col)?;
        }
        let mut cap = IndexVec::with_capacity(self.ctx.form.caps().len());
        let primal_obj = self
            .ctx
            .form
            .costs()
            .dot(&point.x)
            .ok_or(Error::DimensionMismatch)?;
        let mut dual_obj = self
            .ctx
            .form
            .rhs()
            .dot(&point.y)
            .ok_or(Error::DimensionMismatch)?;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let multiplier = *point.cap_dual.get_checked(slot)?;
            *dual.get_checked_mut(entry.col)? += multiplier;
            dual_obj -= entry.bound * multiplier;
            let _ = cap.push(
                entry.bound * point.tau
                    - *point.x.get_checked(entry.col)?
                    - *point.cap_slack.get_checked(slot)?,
            )?;
        }
        Ok(Residuals {
            primal,
            cap,
            dual,
            gap: point.kappa + primal_obj - dual_obj,
            primal_obj,
            dual_obj,
        })
    }

    /// Returns a terminal outcome once the iterate proves one.
    fn classify(&self, residuals: &Residuals) -> Result<Option<BarrierOutcome>, Error> {
        if let Some(point) = self.optimal_point(residuals)? {
            return Ok(Some(BarrierOutcome::Optimal(point)));
        }
        let tau = self.state.point.tau;
        let kappa = self.state.point.kappa;
        if !tau.is_finite()
            || !kappa.is_finite()
            || !residuals.primal_obj.is_finite()
            || !residuals.dual_obj.is_finite()
            || kappa.total_cmp(&(RAY_RATIO * tau)).is_le()
        {
            return Ok(None);
        }
        if residuals.dual_obj.total_cmp(&0.0).is_gt() {
            let mut worst = Peak::ZERO;
            for (col, &value) in residuals.dual.iter() {
                worst.raise((*self.ctx.form.costs().get_checked(col)? * tau - value).abs());
            }
            let worst = worst.get();
            if worst.is_finite() && worst.total_cmp(&(RAY_TOL * residuals.dual_obj)).is_le() {
                return Ok(Some(BarrierOutcome::PrimalInfeasible));
            }
        }
        if residuals.primal_obj.total_cmp(&0.0).is_lt() {
            let mut worst = Peak::ZERO;
            for (row, &value) in residuals.primal.iter() {
                worst.raise((*self.ctx.form.rhs().get_checked(row)? * tau - value).abs());
            }
            for (slot, &value) in residuals.cap.iter() {
                let entry = self
                    .ctx
                    .form
                    .caps()
                    .get(slot)
                    .ok_or(Error::DimensionMismatch)?;
                worst.raise((entry.bound * tau - value).abs());
            }
            let worst = worst.get();
            if worst.is_finite() && worst.total_cmp(&(RAY_TOL * -residuals.primal_obj)).is_le() {
                return Ok(Some(BarrierOutcome::DualInfeasible));
            }
        }
        Ok(None)
    }

    /// Recovers the original-space point when both the embedding and the unscaled
    /// residuals meet the policy tolerances.
    fn optimal_point(&self, residuals: &Residuals) -> Result<Option<BarrierPoint>, Error> {
        let tau = self.state.point.tau;
        if !tau.is_finite() || tau.total_cmp(&0.0).is_le() {
            return Ok(None);
        }
        let primal_tol = TARGET_MARGIN * self.ctx.numerics.primal_tol().get();
        let dual_tol = TARGET_MARGIN * self.ctx.numerics.dual_tol().get();
        let mut is_close = residuals
            .primal
            .norm_inf()
            .total_cmp(&(primal_tol * tau * self.ctx.rhs_scale))
            .is_le()
            && residuals
                .dual
                .norm_inf()
                .total_cmp(&(dual_tol * tau * self.ctx.cost_scale))
                .is_le();
        for (slot, &value) in residuals.cap.iter() {
            let entry = self
                .ctx
                .form
                .caps()
                .get(slot)
                .ok_or(Error::DimensionMismatch)?;
            let scale = 1.0 + entry.bound.abs();
            is_close &= value.abs().total_cmp(&(primal_tol * tau * scale)).is_le();
        }
        if !is_close {
            return Ok(None);
        }
        let primal_obj = self.ctx.form.unscale_objective(residuals.primal_obj / tau);
        let dual_obj = self.ctx.form.unscale_objective(residuals.dual_obj / tau);
        let total = primal_obj + self.ctx.form.offset();
        if !primal_obj.is_finite() || !dual_obj.is_finite() || !total.is_finite() {
            return Ok(None);
        }
        // Both objectives share the offset, so the gap is taken before adding it.
        let gap = (primal_obj - dual_obj).abs();
        // The offset may cancel the objective, so it takes part in the scale.
        let scale = 1.0 + f64_max(total.abs(), self.ctx.form.offset().abs());
        if gap
            .total_cmp(&(f64_min(primal_tol, dual_tol) * scale))
            .is_gt()
        {
            return Ok(None);
        }
        let mut x = self.state.point.x.clone();
        let mut y = self.state.point.y.clone();
        for value in x.as_mut_slice() {
            *value /= tau;
        }
        for value in y.as_mut_slice() {
            *value /= tau;
        }
        let point = self.ctx.form.recover(self.ctx.view, &x, &y)?;
        let accuracy = point.accuracy(self.ctx.view)?;
        let is_accurate = accuracy
            .primal
            .total_cmp(&self.ctx.numerics.primal_tol().get())
            .is_le()
            && accuracy
                .dual
                .total_cmp(&self.ctx.numerics.dual_tol().get())
                .is_le();
        Ok(is_accurate.then_some(point))
    }

    /// Refreshes the diagonal weights from the current iterate.
    fn update_weights(&mut self) -> Result<(), Error> {
        let len = self.state.weights.len();
        for col_idx in 0..len {
            let col = StdCol::new(u32::try_from(col_idx).map_err(|_| Error::DimensionMismatch)?);
            let x = Self::divisor(*self.state.point.x.get_checked(col)?)?;
            *self.state.weights.get_checked_mut(col)? =
                *self.state.point.z.get_checked(col)? / x + PRIMAL_REGULARIZATION;
        }
        for (slot, entry) in self.ctx.form.caps().iter() {
            *self.state.weights.get_checked_mut(entry.col)? += self.cap_ratio(slot)?;
        }
        for value in self.state.weights.as_mut_slice() {
            *value = 1.0 / *value;
        }
        Ok(())
    }

    /// Returns `v / w` for the cap at `slot`.
    fn cap_ratio(&self, slot: StdCap) -> Result<f64, Error> {
        Ok(*self.state.point.cap_dual.get_checked(slot)?
            / Self::divisor(*self.state.point.cap_slack.get_checked(slot)?)?)
    }

    /// Builds complementarity targets `center - x z`, less the second-order term of `affine`.
    fn targets(&self, center: f64, affine: Option<&Iterate>) -> Result<Targets, Error> {
        let point = &self.state.point;
        let mut out = Targets {
            xz: IndexVec::with_capacity(point.x.len()),
            cap: IndexVec::with_capacity(point.cap_slack.len()),
            tau_kappa: center - point.tau * point.kappa,
        };
        for (col, &x) in point.x.iter() {
            let mut value = center - x * *point.z.get_checked(col)?;
            if let Some(dir) = affine {
                value -= *dir.x.get_checked(col)? * *dir.z.get_checked(col)?;
            }
            let _ = out.xz.push(value)?;
        }
        for (slot, &slack) in point.cap_slack.iter() {
            let mut value = center - slack * *point.cap_dual.get_checked(slot)?;
            if let Some(dir) = affine {
                value -= *dir.cap_slack.get_checked(slot)? * *dir.cap_dual.get_checked(slot)?;
            }
            let _ = out.cap.push(value)?;
        }
        if let Some(dir) = affine {
            out.tau_kappa -= dir.tau * dir.kappa;
        }
        Ok(out)
    }

    /// Solves for the part of the direction proportional to `d tau`.
    ///
    /// Reports [`Error::NumericalFailure`] unless the pivot is finite and positive.
    fn tau_column(&self, control: &mut RunControl<'_>) -> Result<TauColumn, Error> {
        // Costs shifted by the cap coupling `u v / w`.
        let mut lean = self.ctx.form.costs().clone();
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            *lean.get_checked_mut(entry.col)? -= entry.bound * ratio;
        }
        let Condensed { y, x } = self.condensed_solve(self.ctx.form.rhs(), &lean, control)?;
        // `kappa / tau + b^T y - c^T x + u^T (v / w) (u - x)` collapses to this sum of
        // squares, which stays positive where the direct form would cancel.
        let mut pivot = self.state.point.kappa / Self::divisor(self.state.point.tau)?;
        for (col, &value) in x.iter() {
            let inverse = *self.state.point.z.get_checked(col)?
                / Self::divisor(*self.state.point.x.get_checked(col)?)?;
            pivot += (inverse + PRIMAL_REGULARIZATION) * value * value;
        }
        for (row, &value) in y.iter() {
            pivot += *self.state.factor.shifts().get_checked(row)? * value * value;
        }
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            let slide = entry.bound - *x.get_checked(entry.col)?;
            pivot += ratio * slide * slide;
        }
        let pivot = Self::divisor(pivot)?;
        Ok(TauColumn { y, x, pivot })
    }

    /// Solves the condensed system for the given right-hand sides.
    fn condensed_solve(
        &self,
        primal: &IndexVec<StdRow, f64>,
        dual: &IndexVec<StdCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<Condensed, Error> {
        let mut weighted = dual.clone();
        for (col, slot) in weighted.iter_mut() {
            *slot *= *self.state.weights.get_checked(col)?;
        }
        let mut rhs = self.ctx.form.mul(&weighted)?;
        if rhs.axpy(1.0, primal).is_err() {
            return Err(Error::DimensionMismatch);
        }
        let y = self
            .state
            .factor
            .solve(self.ctx.form, &self.state.weights, &rhs, control)?;
        let mut x = self.ctx.form.mul_transpose(&y)?;
        for (col, slot) in x.iter_mut() {
            *slot = (*slot - *dual.get_checked(col)?) * *self.state.weights.get_checked(col)?;
        }
        let _ = control.record(CounterFamily::Scan, self.ctx.scan_ops);
        if !y.norm_inf().is_finite() || !x.norm_inf().is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierCondensed,
            });
        }
        Ok(Condensed { y, x })
    }

    /// Solves the Newton system that reduces every linear residual by factor `1 - eta`.
    ///
    /// Near a solution, or when the `d tau` column is huge because `b` is outside the
    /// range of `A`, the reduced solve cancels. Refining the full system recovers the
    /// lost digits. A stop condition ends refinement early.
    fn direction(
        &self,
        residuals: &Residuals,
        column: &TauColumn,
        targets: &Targets,
        eta: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Iterate, Error> {
        let mut dir = self.reduced_direction(residuals, column, targets, eta, control)?;
        let accepted = REFINE_TOL * eta * residuals.norm() + REFINE_FLOOR;
        let mut error = self.newton_error(residuals, &dir, eta)?;
        let mut norm = error.norm();
        let settled = Targets {
            xz: IndexVec::constant(self.state.point.x.len(), 0.0),
            cap: IndexVec::constant(self.state.point.cap_slack.len(), 0.0),
            tau_kappa: 0.0,
        };
        for _ in 0..MAX_REFINEMENTS {
            if norm.total_cmp(&accepted).is_le() || control.is_stopped() {
                break;
            }
            let mut trial = match self.reduced_direction(&error, column, &settled, 1.0, control) {
                Ok(trial) => trial,
                // The unrefined direction is still finite and may be good enough.
                Err(Error::NumericalFailure { .. }) => break,
                Err(other) => return Err(other),
            };
            trial.advance(1.0, &dir)?;
            let next = self.newton_error(residuals, &trial, eta)?;
            let _ = control.record(CounterFamily::Scan, self.ctx.scan_ops);
            let next_norm = next.norm();
            if !next_norm.is_finite() || next_norm.total_cmp(&(0.5 * norm)).is_gt() {
                break;
            }
            dir = trial;
            norm = next_norm;
            error = next;
        }
        Ok(dir)
    }

    /// Returns the part of `eta * residuals` that `dir` fails to remove.
    fn newton_error(
        &self,
        residuals: &Residuals,
        dir: &Iterate,
        eta: f64,
    ) -> Result<Residuals, Error> {
        let mut error = self.residuals(dir)?;
        if error.primal.axpy(eta, &residuals.primal).is_err()
            || error.cap.axpy(eta, &residuals.cap).is_err()
            || error.dual.axpy(eta, &residuals.dual).is_err()
        {
            return Err(Error::DimensionMismatch);
        }
        error.gap += eta * residuals.gap;
        Ok(error)
    }

    /// Solves the Newton system once by elimination.
    ///
    /// Reports [`Error::NumericalFailure`] when a denominator has underflowed or the
    /// direction is not finite.
    fn reduced_direction(
        &self,
        residuals: &Residuals,
        column: &TauColumn,
        targets: &Targets,
        eta: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Iterate, Error> {
        let point = &self.state.point;
        let tau = Self::divisor(point.tau)?;
        let mut primal = residuals.primal.clone();
        for value in primal.as_mut_slice() {
            *value *= eta;
        }
        let mut dual: IndexVec<StdCol, f64> = IndexVec::with_capacity(point.x.len());
        for (col, &x) in point.x.iter() {
            let x = Self::divisor(x)?;
            let _ = dual.push(
                eta * *residuals.dual.get_checked(col)? - *targets.xz.get_checked(col)? / x,
            )?;
        }
        // `cap_rest` is the part of `d v` that depends on neither `d x` nor `d tau`.
        let mut cap_rest: IndexVec<StdCap, f64> = IndexVec::with_capacity(point.cap_slack.len());
        let mut gap = eta * residuals.gap + targets.tau_kappa / tau;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let rest = (*targets.cap.get_checked(slot)?
                - *point.cap_dual.get_checked(slot)? * eta * *residuals.cap.get_checked(slot)?)
                / Self::divisor(*point.cap_slack.get_checked(slot)?)?;
            *dual.get_checked_mut(entry.col)? += rest;
            gap += entry.bound * rest;
            let _ = cap_rest.push(rest)?;
        }
        let Condensed {
            y: mut dy,
            x: mut dx,
        } = self.condensed_solve(&primal, &dual, control)?;
        gap += self
            .ctx
            .form
            .costs()
            .dot(&dx)
            .ok_or(Error::DimensionMismatch)?
            - self
                .ctx
                .form
                .rhs()
                .dot(&dy)
                .ok_or(Error::DimensionMismatch)?;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            gap += entry.bound * ratio * *dx.get_checked(entry.col)?;
        }
        let dtau = gap / Self::divisor(column.pivot)?;
        if dy.axpy(dtau, &column.y).is_err() || dx.axpy(dtau, &column.x).is_err() {
            return Err(Error::DimensionMismatch);
        }

        let mut dz: IndexVec<StdCol, f64> = IndexVec::with_capacity(dx.len());
        for (col, &delta) in dx.iter() {
            let value = (*targets.xz.get_checked(col)? - *point.z.get_checked(col)? * delta)
                / *point.x.get_checked(col)?;
            let _ = dz.push(value)?;
        }
        let mut cap_slack = IndexVec::with_capacity(cap_rest.len());
        let mut cap_dual = IndexVec::with_capacity(cap_rest.len());
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            let slide = entry.bound * dtau - *dx.get_checked(entry.col)?;
            let _ = cap_slack.push(eta * *residuals.cap.get_checked(slot)? + slide)?;
            let _ = cap_dual.push(*cap_rest.get_checked(slot)? - ratio * slide)?;
        }
        let kappa = (targets.tau_kappa - point.kappa * dtau) / tau;
        let dir = Iterate {
            x: dx,
            z: dz,
            cap_slack,
            cap_dual,
            y: dy,
            tau: dtau,
            kappa,
        };
        if dir.is_finite() {
            Ok(dir)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::BarrierDirection,
            })
        }
    }
}

#[cfg(test)]
mod tests;
