//! Reduction loop over working variable bounds and active rows.
//!
//! Row bounds are never shifted while reducing. A removed variable is one whose working
//! bounds have collapsed to a point, and activities include it at that value, so every
//! test runs in [`Wide`] arithmetic against the original data. Only
//! [`Reducer::finish`] shifts row bounds and the objective offset into `i64`, keeping
//! any fixed variable whose substitution would leave that range.

use std::collections::VecDeque;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec, Key};
use milp_core::util::{u32_to_usize, usize_to_u64};
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::recovery::{Costs, Postsolve, Step, Tightened};
use super::{Outcome, Reduced};
use crate::bound;
use crate::cert::{OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::slot::{self, Row, Var};

/// Scan effort allowed per unit of model size before reduction settles for what it has.
const EFFORT_FACTOR: u64 = 64;

/// An exact value left the 384-bit range.
const OVERFLOW: Error = Error::NumericalFailure {
    stage: "presolve_reduce",
};

/// First-in first-out worklist holding each key at most once.
struct Worklist<K> {
    queue: VecDeque<K>,
    queued: BitSet<K>,
}

impl<K: Key> Worklist<K> {
    /// Creates a worklist over `count` possible keys, holding `keys` in order.
    fn new(
        kind: &'static str,
        count: usize,
        keys: impl Iterator<Item = K>,
    ) -> Result<Worklist<K>, Error> {
        let len = slot::checked_len(kind, count)?;
        let mut list = Worklist {
            queue: VecDeque::with_capacity(count),
            queued: BitSet::new(len),
        };
        for key in keys {
            list.push(key);
        }
        Ok(list)
    }

    fn push(&mut self, key: K) {
        if self.queued.insert(key) {
            self.queue.push_back(key);
        }
    }

    fn pop(&mut self) -> Option<K> {
        let key = self.queue.pop_front()?;
        let _ = self.queued.remove(key);
        Some(key)
    }

    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Bound a singleton row places on one side of its open variable.
enum Implied {
    /// No tighter than the bound already in force.
    Slack,
    /// Tighter and representable.
    Tighter(i64),
    /// Tighter but fractional or outside `i64`, so the row must stay.
    Inexact,
}

/// Why the reduction loop ended.
enum Verdict {
    /// Nothing left to do within the effort limit.
    Settled,
    /// This row multiplier alone contradicts the working bounds.
    Contradiction(Row, Value),
    /// A cooperative limit fired.
    Stopped(StopKind),
}

/// Working state of one presolve run.
pub(super) struct Reducer<'m> {
    model: &'m Model,
    bounds: IndexVec<Var, Interval<i64>>,
    active: BitSet<Row>,
    row_work: Worklist<Row>,
    var_work: Worklist<Var>,
    steps: Vec<Step>,
    effort: u64,
}

impl<'m> Reducer<'m> {
    pub(super) fn new(model: &'m Model) -> Result<Reducer<'m>, Error> {
        let mut active = BitSet::new(slot::checked_len("model.rows", model.row_count())?);
        active.fill_all();
        let rows = model.row_bounds().keys();
        let open = model.bounds().iter().filter(|(_, iv)| !iv.is_fixed());
        let vars = open.map(|(var, _)| var);
        Ok(Reducer {
            model,
            bounds: model.bounds().clone(),
            active,
            row_work: Worklist::new("model.rows", model.row_count(), rows)?,
            var_work: Worklist::new("model.vars", model.var_count(), vars)?,
            steps: Vec::new(),
            effort: 0,
        })
    }

    /// Reduces to a fixpoint and builds the resulting [`Outcome`].
    pub(super) fn run(mut self, control: &mut RunControl<'_>) -> Result<Outcome, Error> {
        let mut verdict = self.reduce(control)?;
        if matches!(verdict, Verdict::Settled) && !self.is_fixpoint() && self.is_closed() {
            verdict = self.close(control)?;
        }
        let resolved = match verdict {
            Verdict::Stopped(stop) => return Ok(Outcome::Stopped(stop)),
            Verdict::Contradiction(row, y) => {
                self.charge_check(control);
                Step::lift_farkas(&self.steps, self.model, [(row, y)]).map(Outcome::Infeasible)
            }
            Verdict::Settled if self.active.count_ones() == 0 => {
                self.charge_check(control);
                self.resolve()
            }
            Verdict::Settled if self.is_untouched() => return Ok(self.pass_through(control)),
            Verdict::Settled => return self.finish(control),
        };
        match resolved {
            // The certificate left the exact range, so hand the model over untouched.
            Err(Error::NumericalFailure { .. }) => Ok(self.pass_through(control)),
            other => other,
        }
    }

    /// Returns the input model unchanged, with nothing to undo.
    fn pass_through(&self, control: &mut RunControl<'_>) -> Outcome {
        let _ = control.record(CounterFamily::Scan, Ops::new(self.size()));
        Outcome::Reduced(Reduced {
            model: Box::new(self.model.clone()),
            postsolve: Postsolve::identity(self.model),
        })
    }

    /// Returns `true` when no row was dropped and no variable is fixed.
    ///
    /// Tightening a bound always drops a row, so the working bounds are then unchanged.
    fn is_untouched(&self) -> bool {
        u32_to_usize(self.active.count_ones()) == self.model.row_count()
            && self.bounds.iter().all(|(_, iv)| !iv.is_fixed())
    }

    /// Returns the entry, variable, and row count of the input model.
    fn size(&self) -> u64 {
        let model = self.model;
        let lines = model.var_count().saturating_add(model.row_count());
        usize_to_u64(model.nnz().saturating_add(lines))
    }

    fn reduce(&mut self, control: &mut RunControl<'_>) -> Result<Verdict, Error> {
        let limit = self.size().saturating_mul(EFFORT_FACTOR);
        while !self.is_fixpoint() {
            while let Some(row) = self.row_work.pop() {
                if let Some(stop) = control.stop_reason() {
                    return Ok(Verdict::Stopped(stop));
                }
                if self.effort > limit {
                    self.row_work.push(row);
                    return Ok(Verdict::Settled);
                }
                if let Some(y) = self.visit_row(row, control)? {
                    return Ok(Verdict::Contradiction(row, y));
                }
            }
            while let Some(var) = self.var_work.pop() {
                if let Some(stop) = control.stop_reason() {
                    return Ok(Verdict::Stopped(stop));
                }
                if self.effort > limit {
                    self.var_work.push(var);
                    return Ok(Verdict::Settled);
                }
                self.visit_var(var, control)?;
            }
        }
        Ok(control
            .stop_reason()
            .map_or(Verdict::Settled, Verdict::Stopped))
    }

    /// Returns `true` when no visit is pending, so no reduction applies.
    fn is_fixpoint(&self) -> bool {
        self.row_work.is_empty() && self.var_work.is_empty()
    }

    /// Returns `true` when no rows remain or every variable is fixed.
    fn is_closed(&self) -> bool {
        self.active.count_ones() == 0 || self.bounds.iter().all(|(_, iv)| iv.is_fixed())
    }

    /// Finishes a closed model regardless of the effort limit, in one pass over it.
    fn close(&mut self, control: &mut RunControl<'_>) -> Result<Verdict, Error> {
        for row in self.model.row_bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Verdict::Stopped(stop));
            }
            if let Some(y) = self.visit_row(row, control)? {
                return Ok(Verdict::Contradiction(row, y));
            }
        }
        for var in self.model.bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Verdict::Stopped(stop));
            }
            self.visit_var(var, control)?;
        }
        Ok(control
            .stop_reason()
            .map_or(Verdict::Settled, Verdict::Stopped))
    }

    fn charge(&mut self, entries: usize, control: &mut RunControl<'_>) {
        let ops = usize_to_u64(entries).saturating_add(1);
        self.effort = self.effort.saturating_add(ops);
        let _ = control.record(CounterFamily::Scan, Ops::new(ops));
    }

    fn charge_check(&self, control: &mut RunControl<'_>) {
        let size = self.model.nnz().saturating_add(self.model.var_count());
        let _ = control.record_exact_check(Ops::new(usize_to_u64(size)));
    }

    fn bound(&self, var: Var) -> Result<Interval<i64>, Error> {
        self.bounds
            .get(var)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    /// Replaces the working bounds of `var` and requeues what depends on them.
    fn set_bound(
        &mut self,
        var: Var,
        interval: Interval<i64>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        *self.bounds.get_mut(var).ok_or(Error::DimensionMismatch)? = interval;
        if !interval.is_fixed() {
            self.var_work.push(var);
        }
        let (rows, _) = self.model.col(var).ok_or(Error::DimensionMismatch)?;
        self.charge(rows.len(), control);
        for &row in rows {
            if self.active.contains(row) {
                self.row_work.push(row);
            }
        }
        Ok(())
    }

    fn drop_row(&mut self, row: Row) -> Result<(), Error> {
        let _ = self.active.remove(row);
        let (vars, _) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        for &var in vars {
            if !self.bound(var)?.is_fixed() {
                self.var_work.push(var);
            }
        }
        Ok(())
    }

    /// Applies every row reduction, returning a multiplier when `row` cannot be satisfied.
    fn visit_row(
        &mut self,
        row: Row,
        control: &mut RunControl<'_>,
    ) -> Result<Option<Value>, Error> {
        if !self.active.contains(row) {
            return Ok(None);
        }
        let model = self.model;
        let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        self.charge(vars.len(), control);
        let activity = bound::implied_row_activity(model, &self.bounds, row)?;
        let target = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        let low = target.lower().map(Wide::from_i64);
        let high = target.upper().map(Wide::from_i64);

        if let (Endpoint::Finite(least), Endpoint::Finite(cap)) = (activity.lower(), &high)
            && least > cap
        {
            return Ok(Some(Value::from_i64(-1)));
        }
        if let (Endpoint::Finite(most), Endpoint::Finite(floor)) = (activity.upper(), &low)
            && most < floor
        {
            return Ok(Some(Value::ONE));
        }
        if activity.lower().cmp_lower(&low).is_ge() && activity.upper().cmp_upper(&high).is_le() {
            self.drop_row(row)?;
            return Ok(None);
        }
        if high.is_finite() && *activity.lower() == high {
            self.force(row, BoundSide::Upper, control)?;
            return Ok(None);
        }
        if low.is_finite() && *activity.upper() == low {
            self.force(row, BoundSide::Lower, control)?;
            return Ok(None);
        }

        let mut open = None;
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            if !self.bound(var)?.is_fixed() && open.replace((var, coeff)).is_some() {
                return Ok(None);
            }
        }
        if let Some((var, coeff)) = open {
            self.absorb_singleton(row, var, coeff, control)?;
        }
        Ok(None)
    }

    /// Fixes the open variables of `row`, whose only feasible activity is its `side` bound.
    fn force(
        &mut self,
        row: Row,
        side: BoundSide,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let model = self.model;
        let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut forced: Vec<(Var, i64)> = Vec::new();
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            let interval = self.bound(var)?;
            if interval.is_fixed() {
                continue;
            }
            // Meeting the row's upper bound takes the least activity, and vice versa.
            let rest = if (side == BoundSide::Upper) == (coeff > 0) {
                BoundSide::Lower
            } else {
                BoundSide::Upper
            };
            let value = interval.side(rest).finite().ok_or(Error::InvalidBound)?;
            self.set_bound(var, Interval::point(value), control)?;
            forced.push((var, coeff));
        }
        self.steps.push(Step::Forcing {
            row,
            side,
            vars: forced,
        });
        self.drop_row(row)
    }

    /// Moves a row with one open variable into that variable's bounds when exact.
    fn absorb_singleton(
        &mut self,
        row: Row,
        var: Var,
        coeff: i64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (vars, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut rest = Wide::ZERO;
        for (&other, &a) in vars.iter().zip(coeffs) {
            if other == var {
                continue;
            }
            let value = self
                .bound(other)?
                .lower()
                .finite()
                .ok_or(Error::InvalidBound)?;
            rest = Wide::from_i64(a)
                .checked_mul(&Wide::from_i64(value))
                .and_then(|term| rest.checked_add(&term))
                .ok_or(OVERFLOW)?;
        }

        let target = *self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        let (from_low, from_high) = if coeff > 0 {
            (*target.lower(), *target.upper())
        } else {
            (*target.upper(), *target.lower())
        };
        let current = self.bound(var)?;
        let mut next = current;
        let mut tightened = None;
        let sides = [(BoundSide::Lower, from_low), (BoundSide::Upper, from_high)];
        for (side, endpoint) in sides {
            let Endpoint::Finite(value) = endpoint else {
                continue;
            };
            let implied = Wide::from_i64(value)
                .checked_sub(&rest)
                .and_then(|num| Value::from_integer(num).checked_div(&Value::from_i64(coeff)))
                .ok_or(OVERFLOW)?;
            match Implied::classify(&implied, &current, side) {
                Implied::Slack => {}
                Implied::Inexact => return Ok(()),
                Implied::Tighter(value) => {
                    next = next
                        .tighten(side, Endpoint::Finite(value))
                        .map_err(|_| Error::InvalidBound)?;
                    tightened = Some(Tightened::with(tightened, side));
                }
            }
        }
        let Some(tightened) = tightened else {
            return self.drop_row(row);
        };
        self.steps.push(Step::Singleton {
            row,
            var,
            coeff,
            tightened,
        });
        self.set_bound(var, next, control)?;
        self.drop_row(row)
    }

    /// Fixes `var` when its cost and every active row allow the same bound.
    fn visit_var(&mut self, var: Var, control: &mut RunControl<'_>) -> Result<(), Error> {
        let interval = self.bound(var)?;
        if interval.is_fixed() {
            return Ok(());
        }
        let model = self.model;
        let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
        self.charge(rows.len(), control);
        let cost = model.min_obj_coeff(var).ok_or(Error::DimensionMismatch)?;

        let mut is_empty = true;
        let mut down = cost >= 0;
        let mut up = cost <= 0;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if !self.active.contains(row) {
                continue;
            }
            is_empty = false;
            let target = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let (falling, rising) = if coeff > 0 {
                (target.lower(), target.upper())
            } else {
                (target.upper(), target.lower())
            };
            down &= falling.is_unbounded();
            up &= rising.is_unbounded();
        }

        let value = if is_empty && cost == 0 {
            Some(Reducer::resting_value(&interval))
        } else {
            let at_lower = interval.lower().finite().filter(|_| down);
            at_lower.or_else(|| interval.upper().finite().filter(|_| up))
        };
        if let Some(value) = value {
            self.set_bound(var, Interval::point(value), control)?;
        }
        Ok(())
    }

    /// Returns a value inside `interval`: zero if allowed, otherwise the finite end nearest it.
    fn resting_value(interval: &Interval<i64>) -> i64 {
        match (interval.lower(), interval.upper()) {
            (Endpoint::Finite(lo), _) if *lo > 0 => *lo,
            (_, Endpoint::Finite(hi)) if *hi < 0 => *hi,
            _ => 0,
        }
    }

    /// Certifies the outcome of a model with no rows left.
    ///
    /// Every variable is then fixed or improves forever toward an unbounded side.
    fn resolve(&self) -> Result<Outcome, Error> {
        let mut point: IndexVec<Var, Value> = IndexVec::with_capacity(self.bounds.len());
        let mut ray = None;
        for (var, interval) in self.bounds.iter() {
            let _ = point.push(Value::from_i64(Reducer::resting_value(interval)))?;
            if !interval.is_fixed() && ray.is_none() {
                ray = Some(var);
            }
        }
        if let Some(var) = ray {
            let cost = self
                .model
                .min_obj_coeff(var)
                .ok_or(Error::DimensionMismatch)?;
            let direction = Value::from_i64(-cost.signum());
            return UnboundedRayCertificate::verify(self.model, &point, &[(var, direction)])
                .map(Outcome::Unbounded);
        }
        let mut dual: IndexVec<Row, Value> = IndexVec::new();
        dual.fill(self.model.row_count(), Value::ZERO);
        Step::replay(&self.steps, self.model, &mut dual, Costs::Objective)?;
        OptimalityCertificate::verify(self.model, point, dual).map(Outcome::Optimal)
    }

    /// Builds the reduced model from the active rows and unsubstituted variables.
    fn finish(mut self, control: &mut RunControl<'_>) -> Result<Outcome, Error> {
        let model = self.model;
        let mut shifted = Shifted {
            row_bounds: model.row_bounds().clone(),
            obj_offset: model.obj_offset(),
        };
        let mut builder = Model::builder().with_sense(model.sense());
        let mut fixed: Vec<(Var, i64)> = Vec::new();
        let mut vars: IndexVec<Var, Var> = IndexVec::new();
        for var in model.bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let (col_rows, _) = model.col(var).ok_or(Error::DimensionMismatch)?;
            self.charge(col_rows.len(), control);
            let interval = self.bound(var)?;
            if let (true, Endpoint::Finite(value)) = (interval.is_fixed(), *interval.lower())
                && shifted.substitute(model, &self.active, var, value)?
            {
                fixed.push((var, value));
                continue;
            }
            let obj = model.obj_coeff(var).ok_or(Error::DimensionMismatch)?;
            let _ = builder.add_var(interval, obj)?;
            let _ = vars.push(var)?;
        }
        builder.set_obj_offset(shifted.obj_offset)?;

        let mut new_rows: IndexVec<Row, Option<Row>> = IndexVec::new();
        new_rows.fill(model.row_count(), None);
        let mut rows: IndexVec<Row, Row> = IndexVec::new();
        for row in self.active.iter() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let _ = control.record(CounterFamily::Scan, Ops::new(1));
            let interval = shifted
                .row_bounds
                .get(row)
                .ok_or(Error::DimensionMismatch)?;
            let new_row = builder.add_row(*interval)?;
            *new_rows.get_mut(row).ok_or(Error::DimensionMismatch)? = Some(new_row);
            let _ = rows.push(row)?;
        }
        for (new_var, &var) in vars.iter() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let (col_rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            self.charge(col_rows.len(), control);
            for (&row, &coeff) in col_rows.iter().zip(coeffs) {
                if let Some(new_row) = new_rows.get(row).copied().flatten() {
                    builder.add_entry(new_row, new_var, coeff)?;
                }
            }
        }
        Ok(Outcome::Reduced(Reduced {
            model: Box::new(builder.build()?),
            postsolve: Postsolve::new(model, vars, rows, fixed, self.steps),
        }))
    }
}

impl Implied {
    fn classify(value: &Value, current: &Interval<i64>, side: BoundSide) -> Implied {
        if let Endpoint::Finite(bound) = *current.side(side) {
            let bound = Value::from_i64(bound);
            let is_slack = match side {
                BoundSide::Lower => *value <= bound,
                BoundSide::Upper => *value >= bound,
            };
            if is_slack {
                return Implied::Slack;
            }
        }
        if !value.is_integer() {
            return Implied::Inexact;
        }
        match value.numerator().to_i64() {
            Some(exact) if exact != i64::MIN => Implied::Tighter(exact),
            _ => Implied::Inexact,
        }
    }
}

/// Row bounds and objective offset after substituting fixed variables.
struct Shifted {
    row_bounds: IndexVec<Row, Interval<i64>>,
    obj_offset: i64,
}

impl Shifted {
    /// Substitutes `var = value`, or returns `false` unchanged if any result leaves `i64`.
    fn substitute(
        &mut self,
        model: &Model,
        active: &BitSet<Row>,
        var: Var,
        value: i64,
    ) -> Result<bool, Error> {
        let obj = model.obj_coeff(var).ok_or(Error::DimensionMismatch)?;
        let Some(obj_offset) =
            Shifted::narrow(i128::from(self.obj_offset) + i128::from(obj) * i128::from(value))
        else {
            return Ok(false);
        };
        let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
        let mut updates: Vec<(Row, Interval<i64>)> = Vec::with_capacity(rows.len());
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if !active.contains(row) {
                continue;
            }
            let interval = self.row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
            let delta = i128::from(coeff) * i128::from(value);
            let (Some(lower), Some(upper)) = (
                Shifted::shift(*interval.lower(), delta),
                Shifted::shift(*interval.upper(), delta),
            ) else {
                return Ok(false);
            };
            let next = Interval::new(lower, upper).map_err(|_| Error::InvalidBound)?;
            updates.push((row, next));
        }
        for (row, interval) in updates {
            *self
                .row_bounds
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? = interval;
        }
        self.obj_offset = obj_offset;
        Ok(true)
    }

    fn shift(endpoint: Endpoint<i64>, delta: i128) -> Option<Endpoint<i64>> {
        match endpoint {
            Endpoint::Unbounded => Some(Endpoint::Unbounded),
            Endpoint::Finite(value) => {
                Shifted::narrow(i128::from(value) - delta).map(Endpoint::Finite)
            }
        }
    }

    /// Narrows to `i64`, rejecting `i64::MIN` as [`Model`] does.
    fn narrow(value: i128) -> Option<i64> {
        i64::try_from(value).ok().filter(|&v| v != i64::MIN)
    }
}
