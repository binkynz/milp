//! Read-only views of solved or budget-stopped LP iterates.

use milp_core::{clock, util};

use crate::bound::{self, correction, deferred, evaluation, listing, proof};
use crate::dual::devex_weight as weight;
use crate::model::{column, row};
use crate::session::{self, snapshot, trail};
use crate::{cert, scale, slot};

// The share of an objective its largest term's last unit may reach before the sum is taken again.
const CANCELLED: f64 = 1e-9;

/// Slice of `(row, multiplier)` pairs backing a [`View::safe_multipliers`] query.
pub type RowMultipliers<'e> = &'e [(row::Id, bound::Multiplier)];

/// How the terminal iterate's primal vertex was confirmed in exact arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexConfirmation {
    /// No bound was found violated beyond the vertex tolerance. A narrow-scaled LP is taken on its
    /// feasibility tolerances without the exact check, so this does not prove the objective.
    Confirmed,
    /// Exact vertex confirmation failed (`Fit::Outside`), and the solve settled on an outward
    /// steering stand-in; primal feasibility is not yet proven.
    SteeredSurrogate,
    /// The feasibility tolerances could hide a different objective, or an infeasible LP, and going
    /// on under strict ones ended in numerical trouble. Only a solve under
    /// [`policy::Sharpness::On`](crate::policy::Sharpness::On) reports it.
    Doubted,
}

// A sum of products carried with the rounding of every product and partial sum, which is itself
// carried with its own.
#[derive(Clone, Copy, Debug, Default)]
struct Compensated {
    sum: f64,
    lost: f64,
    rest: f64,
}

impl Compensated {
    fn add(&mut self, cost: f64, value: f64) {
        let term = cost * value;
        let mut partial = 0.0_f64;
        util::neumaier_add(&mut self.sum, &mut partial, term);
        util::neumaier_add(&mut self.lost, &mut self.rest, partial);
        util::neumaier_add(&mut self.lost, &mut self.rest, cost.mul_add(value, -term));
    }

    fn sum(&self) -> f64 {
        (self.sum + self.lost) + self.rest
    }
}

/// Read-only view over the terminal iterate produced by [`session::Session::solve`] when
/// [`solve::Outcome::Optimal`](crate::solve::Outcome::Optimal) is returned.
///
/// Check [`View::vertex_confirmation`] to distinguish a primal-confirmed vertex from one settled
/// on a steering stand-in. Floating-point accessors ([`View::objective`], [`View::value`],
/// [`View::dual`], [`View::reduced_cost`], [`View::activity`], [`View::ray_candidates`]) are for
/// steering only. Exact lower bounds and multiplier witnesses come from [`View::safe`],
/// [`View::safe_reduced_cost`], [`View::safe_multipliers`], [`View::safe_correction`], and
/// [`View::safe_wide_correction`].
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct View<'e> {
    engine: &'e session::Session,
}

impl<'e> View<'e> {
    pub(crate) fn new(engine: &'e session::Session) -> View<'e> {
        View { engine }
    }

    /// Reports whether exact vertex confirmation succeeded, the solve settled on an outward
    /// steering stand-in without confirming primal feasibility, or the optimum stayed in doubt.
    #[must_use]
    pub fn vertex_confirmation(&self) -> VertexConfirmation {
        self.engine.last_vertex_confirmation()
    }

    /// Returns the active objective value at the primal iterate in floating point (steering only).
    ///
    /// Fails with [`session::InvariantError`] if the active objective or any term's primal value is
    /// missing from engine state.
    pub fn objective(&self) -> Result<f64, session::InvariantError> {
        let state = self.engine.state();
        let terms = self
            .engine
            .model()
            .objective(state.costs().objective())
            .ok_or(session::InvariantError {
                at: &"solution::objective",
            })?;

        let scaling = self.engine.scaling();
        let (mut sum, mut largest) = (0.0_f64, 0.0_f64);
        for &(var, cost) in terms {
            let term = cost as f64 * (state.primal().value(var)? * scaling.column_factor(var));
            sum += term;
            largest = largest.max(term.abs());
        }
        if largest * f64::EPSILON <= CANCELLED * (1.0 + sum.abs()) {
            return Ok(sum);
        }

        // Terms near a stand-in cancelled down to a sum below their own last units: add them again
        // with every product and partial sum carrying its rounding error.
        let mut total = Compensated::default();
        for &(var, cost) in terms {
            let value = state.primal().value(var)? * scaling.column_factor(var);
            total.add(cost as f64, value);
        }
        Ok(total.sum())
    }

    /// Evaluates (and caches for this optimum) the exact safe dual lower bound.
    ///
    /// Returns `Ok(None)` if exact evaluation overflows 384-bit arithmetic or cannot avoid a
    /// steering stand-in side. Fails with [`session::InvariantError`] only on an internal invariant fault.
    pub fn safe(&self) -> Result<Option<bound::Safe>, session::InvariantError> {
        let binding = self.engine.binding();

        Ok(self
            .proven()?
            .and_then(proof::Evaluated::bound)
            .map(|value| bound::Safe::new(value, binding)))
    }

    /// Evaluates (and caches for this optimum) the exact safe dual lower bound while recording any
    /// newly incurred 384-bit or multi-precision free-column correction work onto `clock` once
    /// per standing optimum.
    ///
    /// Uncorrected dyadic evaluation records zero correction operations. Returns `Ok(None)` if
    /// exact evaluation overflows 384-bit arithmetic or cannot avoid a steering stand-in side.
    /// Fails with [`session::InvariantError`] only on an internal invariant fault.
    pub fn safe_with_clock(
        &self,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::InvariantError> {
        self.recorded(evaluation::CorrectionPolicy::Allow, clock)
    }

    /// Evaluates (and caches for this optimum) an exact safe dual lower bound that prefers dyadic
    /// multipliers, recording its work onto `clock` once per standing optimum.
    ///
    /// Where rounding leaves a reduced cost on a steering stand-in side, the multipliers are first
    /// moved by whole steps of their own grids, and corrected as by [`View::safe_with_clock`] only
    /// where no such steps are found. A stepped bound is cheap and keeps its reduced costs and
    /// multipliers readable, but may lie a few grid units below the corrected one. This shares
    /// the standing optimum's cache slot with [`View::safe_with_clock`] and [`View::safe_direct`]:
    /// once a repaired bound is cached, subsequent safe queries on the same optimum reuse it.
    /// Returns `Ok(None)` and fails as [`View::safe_with_clock`] does.
    pub fn safe_repaired_with_clock(
        &self,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::InvariantError> {
        self.recorded(evaluation::CorrectionPolicy::Repair, clock)
    }

    fn recorded(
        &self,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::InvariantError> {
        let binding = self.engine.binding();
        let engine = self.engine;
        let proven = engine.proof().optimum_with_clock(
            engine.model(),
            engine.scaling(),
            engine.state(),
            correction,
            clock,
        )?;

        Ok(proven
            .and_then(proof::Evaluated::bound)
            .map(|value| bound::Safe::new(value, binding)))
    }

    /// Evaluates only the uncorrected dyadic exact safe dual lower bound, skipping 384-bit
    /// free-column correction and wide widening passes.
    ///
    /// Returns `Ok(None)` if direct evaluation encounters an out-of-range sum or steering
    /// stand-in side. Fails with [`session::InvariantError`] only on an internal invariant fault.
    pub fn safe_direct(&self) -> Result<Option<bound::Safe>, session::InvariantError> {
        let binding = self.engine.binding();
        let engine = self.engine;
        let proven =
            engine
                .proof()
                .optimum_direct(engine.model(), engine.scaling(), engine.state())?;

        Ok(proven
            .and_then(proof::Evaluated::bound)
            .map(|value| bound::Safe::new(value, binding)))
    }

    /// Captures the exact bound evaluation inputs as a [`deferred::Deferred`] token without
    /// running the exact pass now.
    ///
    /// Evaluating the returned token later via [`session::Session::evaluate_deferred`] once the
    /// engine stands at `since` again reproduces [`View::safe`] bit for bit.
    pub fn defer(&self, since: trail::Mark) -> Result<deferred::Deferred, session::InvariantError> {
        self.engine.deferred(since)
    }

    /// Returns the exact reduced cost of `column` behind [`View::safe`], bound to the current
    /// engine state.
    ///
    /// Returns `Ok(None)` if `column` is unknown, no finite safe bound exists, or the bound was
    /// produced by a free-column correction.
    pub fn safe_reduced_cost(
        &self,
        column: column::Id,
    ) -> Result<Option<cert::Reduced>, session::InvariantError> {
        if column.get() >= self.engine.model().columns() {
            return Ok(None);
        }
        let binding = self.engine.binding();

        Ok(self
            .proven()?
            .and_then(|proven| proven.reduced(slot::Var::from(column)))
            .map(|value| cert::Reduced::new(value, binding)))
    }

    /// Returns the active column bounds in model units for `column`.
    #[must_use]
    pub fn column_bounds(&self, column: column::Id) -> Option<column::Bounds> {
        self.engine.bounds(bound::Target::Column(column))
    }

    /// Returns the exact corrected multipliers behind [`View::safe`] when a 384-bit free-column
    /// correction produced the bound, paired with its [`cert::Binding`].
    ///
    /// Returns `Ok(None)` for uncorrected dyadic bounds (use [`View::safe_multipliers`]) and for
    /// wide-pass bounds whose multipliers or exact value exceeded 384 bits (use
    /// [`View::safe_wide_correction`]).
    pub fn safe_correction(
        &self,
    ) -> Result<Option<(cert::Binding, &'e correction::Correction)>, session::InvariantError> {
        let binding = self.engine.binding();

        Ok(self
            .proven()?
            .and_then(proof::Evaluated::correction)
            .map(|correction| (binding, correction)))
    }

    /// Returns the exact multi-limb multipliers behind [`View::safe`] when the wide correction
    /// pass succeeded and [`View::safe_correction`] is `None`.
    ///
    /// Constructed lazily on demand without adding to engine work counters. For a floored wide
    /// bound, the returned listing proves the exact value lying at or above the floored bound.
    pub fn safe_wide_correction(
        &self,
    ) -> Result<Option<(cert::Binding, listing::Listing)>, session::InvariantError> {
        let binding = self.engine.binding();

        Ok(self
            .proven()?
            .and_then(proof::Evaluated::widened)
            .and_then(|widened| widened.listing())
            .map(|listing| (binding, listing)))
    }

    /// Returns the exact dyadic row multipliers behind [`View::safe`] paired with their
    /// [`cert::Binding`], or `Ok(None)` if no finite uncorrected bound was produced.
    pub fn safe_multipliers(
        &self,
    ) -> Result<Option<(cert::Binding, RowMultipliers<'e>)>, session::InvariantError> {
        let binding = self.engine.binding();

        Ok(self
            .proven()?
            .and_then(proof::Evaluated::listed)
            .map(|listed| (binding, listed)))
    }

    /// Returns the primal value of `column` in model units (floating point, steering only), or
    /// `None` if `column` is unknown.
    pub fn value(&self, column: column::Id) -> Option<f64> {
        if column.get() >= self.engine.model().columns() {
            return None;
        }

        self.unscaled(slot::Var::from(column))
    }

    /// Iterates over all structural columns and their floating-point primal values in model units.
    pub fn values(&self) -> impl Iterator<Item = (column::Id, f64)> + '_ {
        (0..self.engine.model().columns()).filter_map(|column| {
            let column = column::Id::new(column);
            self.value(column).map(|value| (column, value))
        })
    }

    /// Returns the basis [`snapshot::Status`] of structural `column`, or `None` if unknown.
    pub fn status(&self, column: column::Id) -> Option<snapshot::Status> {
        if column.get() >= self.engine.model().columns() {
            return None;
        }

        self.status_of(slot::Var::from(column))
    }

    /// Returns the basis [`snapshot::Status`] of `row`'s logical variable, or `None` if unknown.
    pub fn row_status(&self, row: row::Id) -> Option<snapshot::Status> {
        self.status_of(self.engine.scaling().logical_of(slot::Row::from(row))?)
    }

    /// Returns the floating-point reduced cost of `column` in model units (steering only), or
    /// `None` if unknown.
    pub fn reduced_cost(&self, column: column::Id) -> Option<f64> {
        if column.get() >= self.engine.model().columns() {
            return None;
        }

        let state = self.engine.state();
        let var = slot::Var::from(column);
        let d = state.price().reduced(var).ok()?;
        Some(
            d * scale::Scaling::power(state.costs().exponent())
                / self.engine.scaling().column_factor(var),
        )
    }

    /// Iterates over structural columns resting at an active steering stand-in side whose
    /// floating-point reduced cost pushes outward (candidates for unbounded rays).
    ///
    /// A column side that the caller moved away from its built value is a real bound and is not
    /// yielded. Floating point and steering only; use [`View::ray`] to obtain an exact direction.
    pub fn ray_candidates(&self) -> impl Iterator<Item = (column::Id, bound::Side)> + '_ {
        let model = self.engine.model();
        let columns = if model.steered() { model.columns() } else { 0 };
        let boxes = self.engine.state().domain().boxes();

        (0..columns).filter_map(move |column| {
            let column = column::Id::new(column);
            let var = slot::Var::from(column);
            let steering = model.steering_of(var);
            let steering = match (model.bounds(var), boxes.get(var)) {
                (Some(built), Some(&now)) => steering.in_force(built, now),
                _ => steering,
            };
            let side = match self.status(column)? {
                snapshot::Status::Lower if steering.lower.is_steering() => bound::Side::Lower,
                snapshot::Status::Upper if steering.upper.is_steering() => bound::Side::Upper,
                snapshot::Status::Basic | snapshot::Status::Lower | snapshot::Status::Upper => {
                    return None;
                }
            };
            let reduced = self.reduced_cost(column)?;
            let outward = match side {
                bound::Side::Lower => reduced > 0.0,
                bound::Side::Upper => reduced < 0.0,
            };
            outward.then_some((column, side))
        })
    }

    /// Assembles a [`cert::PrimalDual`] optimality certificate bundling the verified safe dual
    /// lower bound, dyadic multipliers, exact reduced costs, and primal values anchored at
    /// [`cert::Binding`].
    ///
    /// Returns `Ok(None)` if the vertex is not [`VertexConfirmation::Confirmed`], if no finite
    /// safe dual bound exists, if the bound required a free-column correction or wide widening
    /// (leaving no uncorrected dyadic multipliers or reduced costs), or if any nonbasic variable or
    /// row logical rests on an outward steering stand-in.
    pub fn primal_dual(&self) -> Result<Option<cert::PrimalDual>, session::InvariantError> {
        if self.vertex_confirmation() != VertexConfirmation::Confirmed {
            return Ok(None);
        }
        let Some(safe_bound) = self.safe()? else {
            return Ok(None);
        };
        if self.ray_candidates().next().is_some() || self.row_ray_candidates().next().is_some() {
            return Ok(None);
        }
        let model = self.engine.model();
        let binding = self.engine.binding();
        let Some((_, slice)) = self.safe_multipliers()? else {
            return Ok(None);
        };
        let multipliers = slice.to_vec();
        let mut reduced_costs = Vec::with_capacity(usize::try_from(model.columns()).unwrap_or(0));
        for slot in 0..model.columns() {
            let col = column::Id::new(slot);
            let Some(rc) = self.safe_reduced_cost(col)? else {
                return Ok(None);
            };
            reduced_costs.push((col, rc));
        }
        let primal_values = self.values().collect();
        Ok(Some(cert::PrimalDual::new(
            Some(safe_bound),
            multipliers,
            reduced_costs,
            primal_values,
            binding,
        )))
    }

    /// Computes the exact integral edge direction out of this basis along a nonbasic `column`,
    /// moving away from its current side.
    ///
    /// Performs no pivots and adds no work to engine counters. Returns `Ok(None)` if `column` is
    /// unknown or basic, if the exact basis system exceeds kernel size or 384-bit limits, or if
    /// any reduced integral entry does not fit in `i128`. Fails with [`session::InvariantError`]
    /// only on an internal invariant fault.
    pub fn ray(&self, column: column::Id) -> Result<Option<cert::Ray>, session::InvariantError> {
        if column.get() >= self.engine.model().columns() {
            return Ok(None);
        }

        cert::Ray::edge(self.engine, column)
    }

    /// Iterates over nonbasic row logicals resting at an active steering stand-in side whose
    /// floating-point dual multiplier pushes outward (candidates for unbounded rays under a
    /// structural basis).
    ///
    /// Floating point and steering only; use [`View::row_ray`] to obtain an exact direction.
    pub fn row_ray_candidates(&self) -> impl Iterator<Item = (row::Id, bound::Side)> + '_ {
        let model = self.engine.model();
        let rows = if model.steered() { model.rows() } else { 0 };
        let scaling = self.engine.scaling();
        let price = self.engine.state().price();

        (0..rows).filter_map(move |idx| {
            let row_id = row::Id::new(idx);
            let row_slot = slot::Row::from(row_id);
            let steering = model.ranges().get(row_slot)?.steering();
            let logical = scaling.logical_of(row_slot)?;
            let side = match self.status_of(logical)? {
                snapshot::Status::Lower if steering.lower.is_steering() => bound::Side::Lower,
                snapshot::Status::Upper if steering.upper.is_steering() => bound::Side::Upper,
                snapshot::Status::Basic | snapshot::Status::Lower | snapshot::Status::Upper => {
                    return None;
                }
            };
            let reduced = price.reduced(logical).ok()?;
            let outward = match side {
                bound::Side::Lower => reduced > 0.0,
                bound::Side::Upper => reduced < 0.0,
            };
            outward.then_some((row_id, side))
        })
    }

    /// Computes the exact integral edge direction out of this basis when a nonbasic `row` logical
    /// leaves its active side while all other nonbasic variables stay fixed.
    ///
    /// Performs no pivots and adds no work to engine counters. Returns `Ok(None)` if `row` is
    /// unknown or its logical is basic, if the exact basis system exceeds kernel size or 384-bit
    /// limits, or if any reduced integral entry does not fit in `i128`. Fails with
    /// [`session::InvariantError`] only on an internal invariant fault.
    pub fn row_ray(&self, row: row::Id) -> Result<Option<cert::Ray>, session::InvariantError> {
        cert::Ray::row_edge(self.engine, row)
    }

    /// Returns the floating-point dual multiplier of `row` in model units (steering only), or
    /// `None` if `row` is unknown.
    pub fn dual(&self, row: row::Id) -> Option<f64> {
        let state = self.engine.state();
        let row = slot::Row::from(row);
        let y = state.price().dual(row)?;
        let exponent = self.engine.scaling().exponent(row)?;

        Some(y * scale::Scaling::power(state.costs().exponent() - exponent))
    }

    /// Returns the floating-point activity `a^T x` of `row` in model units (steering only), or
    /// `None` if `row` is unknown.
    pub fn activity(&self, row: row::Id) -> Option<f64> {
        let row = slot::Row::from(row);
        let scaling = self.engine.scaling();
        let value = self
            .engine
            .state()
            .primal()
            .value(scaling.logical_of(row)?)
            .ok()?;

        Some(value * scale::Scaling::power(scaling.exponent(row)?))
    }

    fn proven(&self) -> Result<Option<&'e proof::Evaluated>, session::InvariantError> {
        let engine = self.engine;

        engine
            .proof()
            .optimum(engine.model(), engine.scaling(), engine.state())
    }

    // A structural's value in model units.
    fn unscaled(&self, var: slot::Var) -> Option<f64> {
        let value = self.engine.state().primal().value(var).ok()?;

        Some(value * self.engine.scaling().column_factor(var))
    }

    fn status_of(&self, var: slot::Var) -> Option<snapshot::Status> {
        self.engine
            .state()
            .partition()
            .status(var)
            .ok()
            .map(snapshot::Status::from)
    }
}

/// Read-only view of the primal values, row activities, and basis statuses at the end of the
/// most recent optimal or budget-stopped solve.
///
/// Returned by [`session::Session::iterate`] while no state-mutating call has intervened. Values
/// are floating-point and for steering only (and need not be primal feasible after a budget stop);
/// reading through this view never alters solver state or continuation.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct Iterate<'e> {
    view: View<'e>,
}

impl<'e> Iterate<'e> {
    pub(crate) fn new(engine: &'e session::Session) -> Iterate<'e> {
        Iterate {
            view: View::new(engine),
        }
    }

    /// Returns the basis [`snapshot::Status`] of structural `column`, or `None` if unknown.
    pub fn status(&self, column: column::Id) -> Option<snapshot::Status> {
        self.view.status(column)
    }

    /// Returns the basis [`snapshot::Status`] of `row`'s logical variable, or `None` if unknown.
    pub fn row_status(&self, row: row::Id) -> Option<snapshot::Status> {
        self.view.row_status(row)
    }

    /// Returns the floating-point primal value of `column` in model units, or `None` if unknown.
    pub fn value(&self, column: column::Id) -> Option<f64> {
        self.view.value(column)
    }

    /// Iterates over all structural columns and their floating-point primal values in model units.
    pub fn values(&self) -> impl Iterator<Item = (column::Id, f64)> + '_ {
        self.view.values()
    }

    /// Returns the floating-point activity `a^T x` of `row` in model units, or `None` if unknown.
    pub fn activity(&self, row: row::Id) -> Option<f64> {
        self.view.activity(row)
    }

    /// Returns the active dual steepest-edge pricing weights in basic-variable order when
    /// available, or `None` when Devex reference weights or primal simplex are active.
    pub fn basis_weights(&self) -> Option<Vec<f64>> {
        if self.view.engine.last_engine() != session::ActiveEngine::Dual {
            return None;
        }
        let pricing = self.view.engine.dual().pricing();
        if pricing.weights().provenance() == weight::Provenance::Reference {
            return None;
        }
        let mut kept: Vec<_> = self
            .view
            .engine
            .state()
            .partition()
            .positions()
            .map(|(_, var)| var)
            .zip(pricing.weights().values().iter().copied())
            .collect();
        kept.sort_by_key(|&(var, _)| var);

        Some(kept.into_iter().map(|(_, w)| w).collect())
    }
}

#[cfg(test)]
mod tests {
    // The partial sums lose 2^52, then 1/4 beside it, and 2^52 cancels again.
    #[test]
    fn an_objective_keeps_what_its_lost_parts_lose() {
        let big = 2.0_f64.powi(105);
        let half = 2.0_f64.powi(52);
        let mut total = super::Compensated::default();
        for value in [big, half, 0.25, -half, -big] {
            total.add(1.0, value);
        }
        assert_eq!(total.sum(), 0.25);
    }
}
