//! Reduction loop over working variable bounds and active rows.
//!
//! Row bounds are never shifted while reducing. A removed variable is one whose working
//! bounds have collapsed to a point, and activities include it at that value, so every
//! test runs in [`Wide`] arithmetic against the original data. Only
//! [`Reducer::finish`] shifts row bounds and the objective offset into `i64`, keeping
//! any fixed variable whose substitution would leave that range.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec, Worklist};
use milp_core::util::{narrow_model_i64, u32_to_usize, usize_to_u64};
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::recovery::{Costs, Postsolve, Step, Tightened};
use super::{Outcome, Reduced};
use crate::cert::{CertValue, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::error::{Error, TableKind};
use crate::model::Model;
use crate::slot::{LpCol, LpRow, ReducedCol, ReducedRow};

/// Scan effort allowed per unit of model size before reduction settles for what it has.
const EFFORT_FACTOR: u64 = 64;

/// Scratch buffers reused during one presolve reduction loop.
struct ReduceScratch {
    active: BitSet<LpRow>,
    row_work: Worklist<LpRow>,
    col_work: Worklist<LpCol>,
}

impl ReduceScratch {
    fn new(model: &Model) -> Result<ReduceScratch, Error> {
        let row_len = TableKind::ModelRows.checked_len(model.row_count())?;
        let col_len = TableKind::ModelVars.checked_len(model.var_count())?;
        let mut active = BitSet::new(row_len);
        active.fill_all();
        let mut row_work = Worklist::with_capacity(row_len, model.row_count());
        for row in model.row_bounds().keys() {
            let _ = row_work.push(row);
        }
        let mut col_work = Worklist::with_capacity(col_len, model.var_count());
        for (col, iv) in model.bounds().iter() {
            if !iv.is_fixed() {
                let _ = col_work.push(col);
            }
        }
        Ok(ReduceScratch {
            active,
            row_work,
            col_work,
        })
    }

    fn is_fixpoint(&self) -> bool {
        self.row_work.is_empty() && self.col_work.is_empty()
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
    Contradiction(LpRow, Value),
    /// A cooperative limit fired.
    Stopped(StopKind),
}

/// Working state of one presolve run.
pub(super) struct Reducer<'m> {
    model: &'m Model,
    bounds: IndexVec<LpCol, Interval<i64>>,
    steps: Vec<Step>,
    effort: u64,
}

impl<'m> Reducer<'m> {
    pub(super) fn new(model: &'m Model) -> Result<Reducer<'m>, Error> {
        let _ = TableKind::ModelRows.checked_len(model.row_count())?;
        let _ = TableKind::ModelVars.checked_len(model.var_count())?;
        Ok(Reducer {
            model,
            bounds: model.bounds().clone(),
            steps: Vec::new(),
            effort: 0,
        })
    }

    /// Reduces to a fixpoint and builds the resulting [`Outcome`].
    pub(super) fn run(mut self, control: &mut RunControl<'_>) -> Result<Outcome, Error> {
        let mut scratch = ReduceScratch::new(self.model)?;
        let mut verdict = self.reduce(&mut scratch, control)?;
        if matches!(verdict, Verdict::Settled) && !scratch.is_fixpoint() && self.is_closed(&scratch)
        {
            verdict = self.close(&mut scratch, control)?;
        }
        let resolved = match verdict {
            Verdict::Stopped(stop) => return Ok(Outcome::Stopped(stop)),
            Verdict::Contradiction(row, y) => {
                self.charge_check(control);
                Step::lift_farkas(&self.steps, self.model, [(row, CertValue::Small(y))])
                    .map(Outcome::Infeasible)
            }
            Verdict::Settled if scratch.active.count_ones() == 0 => {
                self.charge_check(control);
                self.resolve()
            }
            Verdict::Settled if self.is_untouched(&scratch) => return self.pass_through(control),
            Verdict::Settled => return self.finish(&scratch, control),
        };
        match resolved {
            // The certificate left the exact range, so hand the model over untouched.
            Err(Error::ExactOverflow) => self.pass_through(control),
            other => other,
        }
    }

    /// Returns the input model unchanged, with nothing to undo.
    fn pass_through(&self, control: &mut RunControl<'_>) -> Result<Outcome, Error> {
        let _ = control.record(CounterFamily::Scan, Ops::new(self.size()));
        Ok(Outcome::Reduced(Reduced {
            model: Box::new(self.model.clone()),
            postsolve: Postsolve::identity(self.model)?,
        }))
    }

    /// Returns `true` when no row was dropped and no variable is fixed.
    ///
    /// Tightening a bound always drops a row, so the working bounds are then unchanged.
    fn is_untouched(&self, scratch: &ReduceScratch) -> bool {
        u32_to_usize(scratch.active.count_ones()) == self.model.row_count()
            && self.bounds.iter().all(|(_, iv)| !iv.is_fixed())
    }

    /// Returns the entry, variable, and row count of the input model.
    fn size(&self) -> u64 {
        let model = self.model;
        let lines = model.var_count().saturating_add(model.row_count());
        usize_to_u64(model.nnz().saturating_add(lines))
    }

    fn reduce(
        &mut self,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Verdict, Error> {
        let limit = self.size().saturating_mul(EFFORT_FACTOR);
        while !scratch.is_fixpoint() {
            while let Some(row) = scratch.row_work.pop() {
                if let Some(stop) = control.stop_reason() {
                    return Ok(Verdict::Stopped(stop));
                }
                if self.effort > limit {
                    scratch.row_work.push(row);
                    return Ok(Verdict::Settled);
                }
                if let Some(y) = self.visit_row(row, scratch, control)? {
                    return Ok(Verdict::Contradiction(row, y));
                }
            }
            while let Some(col) = scratch.col_work.pop() {
                if let Some(stop) = control.stop_reason() {
                    return Ok(Verdict::Stopped(stop));
                }
                if self.effort > limit {
                    scratch.col_work.push(col);
                    return Ok(Verdict::Settled);
                }
                self.visit_col(col, scratch, control)?;
            }
        }
        Ok(control
            .stop_reason()
            .map_or(Verdict::Settled, Verdict::Stopped))
    }

    /// Returns `true` when no rows remain or every variable is fixed.
    fn is_closed(&self, scratch: &ReduceScratch) -> bool {
        scratch.active.count_ones() == 0 || self.bounds.iter().all(|(_, iv)| iv.is_fixed())
    }

    /// Finishes a closed model regardless of the effort limit, in one pass over it.
    fn close(
        &mut self,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Verdict, Error> {
        for row in self.model.row_bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Verdict::Stopped(stop));
            }
            if let Some(y) = self.visit_row(row, scratch, control)? {
                return Ok(Verdict::Contradiction(row, y));
            }
        }
        for col in self.model.bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Verdict::Stopped(stop));
            }
            self.visit_col(col, scratch, control)?;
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

    fn bound(&self, col: LpCol) -> Result<Interval<i64>, Error> {
        self.bounds
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    /// Replaces the working bounds of `col` and requeues what depends on them.
    fn set_bound(
        &mut self,
        col: LpCol,
        interval: Interval<i64>,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        *self.bounds.get_mut(col).ok_or(Error::DimensionMismatch)? = interval;
        if !interval.is_fixed() {
            scratch.col_work.push(col);
        }
        let (rows, _) = self.model.col(col).ok_or(Error::DimensionMismatch)?;
        self.charge(rows.len(), control);
        for &row in rows {
            if scratch.active.contains(row) {
                scratch.row_work.push(row);
            }
        }
        Ok(())
    }

    fn drop_row(&self, row: LpRow, scratch: &mut ReduceScratch) -> Result<(), Error> {
        let _ = scratch.active.remove(row);
        let (cols, _) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        for &col in cols {
            if !self.bound(col)?.is_fixed() {
                scratch.col_work.push(col);
            }
        }
        Ok(())
    }

    /// Applies every row reduction, returning a multiplier when `row` cannot be satisfied.
    fn visit_row(
        &mut self,
        row: LpRow,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<Value>, Error> {
        if !scratch.active.contains(row) {
            return Ok(None);
        }
        let model = self.model;
        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        self.charge(cols.len(), control);
        let activity = model.implied_row_activity(&self.bounds, row)?;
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
            self.drop_row(row, scratch)?;
            return Ok(None);
        }
        if high.is_finite() && *activity.lower() == high {
            self.force(row, BoundSide::Upper, scratch, control)?;
            return Ok(None);
        }
        if low.is_finite() && *activity.upper() == low {
            self.force(row, BoundSide::Lower, scratch, control)?;
            return Ok(None);
        }

        let mut open = None;
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if !self.bound(col)?.is_fixed() && open.replace((col, coeff)).is_some() {
                return Ok(None);
            }
        }
        if let Some((col, coeff)) = open {
            self.absorb_singleton(row, col, coeff, scratch, control)?;
        }
        Ok(None)
    }

    /// Fixes the open variables of `row`, whose only feasible activity is its `side` bound.
    fn force(
        &mut self,
        row: LpRow,
        side: BoundSide,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let model = self.model;
        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut forced: Vec<(LpCol, i64)> = Vec::new();
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            let interval = self.bound(col)?;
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
            self.set_bound(col, Interval::point(value), scratch, control)?;
            forced.push((col, coeff));
        }
        self.steps.push(Step::Forcing {
            row,
            side,
            cols: forced,
        });
        self.drop_row(row, scratch)
    }

    /// Moves a row with one open variable into that variable's bounds when exact.
    fn absorb_singleton(
        &mut self,
        row: LpRow,
        col: LpCol,
        coeff: i64,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut rest = Wide::ZERO;
        for (&other, &a) in cols.iter().zip(coeffs) {
            if other == col {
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
                .ok_or(Error::ExactOverflow)?;
        }

        let target = *self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        let (from_low, from_high) = if coeff > 0 {
            (*target.lower(), *target.upper())
        } else {
            (*target.upper(), *target.lower())
        };
        let current = self.bound(col)?;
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
                .ok_or(Error::ExactOverflow)?;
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
            return self.drop_row(row, scratch);
        };
        self.steps.push(Step::Singleton {
            row,
            col,
            coeff,
            tightened,
        });
        self.set_bound(col, next, scratch, control)?;
        self.drop_row(row, scratch)
    }

    /// Fixes `col` when its cost and every active row allow the same bound.
    fn visit_col(
        &mut self,
        col: LpCol,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let interval = self.bound(col)?;
        if interval.is_fixed() {
            return Ok(());
        }
        let model = self.model;
        let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
        self.charge(rows.len(), control);
        let cost = model.min_obj_coeff(col).ok_or(Error::DimensionMismatch)?;

        let mut is_empty = true;
        let mut down = cost >= 0;
        let mut up = cost <= 0;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if !scratch.active.contains(row) {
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
            Some(Self::resting_value(&interval))
        } else {
            let at_lower = interval.lower().finite().filter(|_| down);
            at_lower.or_else(|| interval.upper().finite().filter(|_| up))
        };
        if let Some(value) = value {
            self.set_bound(col, Interval::point(value), scratch, control)?;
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
        let mut point: IndexVec<LpCol, Value> = IndexVec::with_capacity(self.bounds.len());
        let mut ray = None;
        for (col, interval) in self.bounds.iter() {
            let _ = point.push(Value::from_i64(Self::resting_value(interval)))?;
            if !interval.is_fixed() && ray.is_none() {
                ray = Some(col);
            }
        }
        if let Some(col) = ray {
            let cost = self
                .model
                .min_obj_coeff(col)
                .ok_or(Error::DimensionMismatch)?;
            let direction = Value::from_i64(-cost.signum());
            return UnboundedRayCertificate::verify(self.model, &point, &[(col, direction)])
                .map(Outcome::Unbounded);
        }
        let mut dual: IndexVec<LpRow, CertValue> = IndexVec::new();
        dual.fill(self.model.row_count(), CertValue::ZERO);
        Step::replay(&self.steps, self.model, &mut dual, Costs::Objective)?;
        let primal =
            IndexVec::try_from_iter(point.as_slice().iter().copied().map(CertValue::Small))?;
        OptimalityCertificate::verify_exact(self.model, primal, dual).map(Outcome::Optimal)
    }

    /// Builds the reduced model from the active rows and unsubstituted variables.
    fn finish(
        mut self,
        scratch: &ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Outcome, Error> {
        let model = self.model;
        let mut shifted = Shifted {
            row_bounds: model.row_bounds().clone(),
            obj_offset: model.obj_offset(),
        };
        let mut builder = Model::builder().with_sense(model.sense());
        let mut fixed: Vec<(LpCol, i64)> = Vec::new();
        let mut cols: IndexVec<ReducedCol, LpCol> = IndexVec::new();
        let mut col_handles: Vec<LpCol> = Vec::new();
        for col in model.bounds().keys() {
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let (col_rows, _) = model.col(col).ok_or(Error::DimensionMismatch)?;
            self.charge(col_rows.len(), control);
            let interval = self.bound(col)?;
            if let (true, Endpoint::Finite(value)) = (interval.is_fixed(), *interval.lower())
                && shifted.substitute(model, &scratch.active, col, value)?
            {
                fixed.push((col, value));
                continue;
            }
            let obj = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let new_col = builder.add_var(interval, obj)?;
            let _ = cols.push(col)?;
            col_handles.push(new_col);
        }
        builder.set_obj_offset(shifted.obj_offset)?;

        let mut new_rows: IndexVec<LpRow, Option<LpRow>> = IndexVec::new();
        new_rows.fill(model.row_count(), None);
        let mut rows: IndexVec<ReducedRow, LpRow> = IndexVec::new();
        for row in scratch.active.iter() {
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
        for (&new_col, &orig_col) in col_handles.iter().zip(cols.as_slice()) {
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let (col_rows, coeffs) = model.col(orig_col).ok_or(Error::DimensionMismatch)?;
            self.charge(col_rows.len(), control);
            for (&row, &coeff) in col_rows.iter().zip(coeffs) {
                if let Some(new_row) = new_rows.get(row).copied().flatten() {
                    builder.add_entry(new_row, new_col, coeff)?;
                }
            }
        }
        Ok(Outcome::Reduced(Reduced {
            model: Box::new(builder.build()?),
            postsolve: Postsolve::new(model, cols, rows, fixed, self.steps),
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
    row_bounds: IndexVec<LpRow, Interval<i64>>,
    obj_offset: i64,
}

impl Shifted {
    /// Substitutes `col = value`, or returns `false` unchanged if any result leaves `i64`.
    fn substitute(
        &mut self,
        model: &Model,
        active: &BitSet<LpRow>,
        col: LpCol,
        value: i64,
    ) -> Result<bool, Error> {
        let obj = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
        let Some(obj_offset) =
            narrow_model_i64(i128::from(self.obj_offset) + i128::from(obj) * i128::from(value))
        else {
            return Ok(false);
        };
        let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
        let mut updates: Vec<(LpRow, Interval<i64>)> = Vec::with_capacity(rows.len());
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if !active.contains(row) {
                continue;
            }
            let interval = self.row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
            let delta = i128::from(coeff) * i128::from(value);
            let (Some(lower), Some(upper)) = (
                Self::shift(*interval.lower(), delta),
                Self::shift(*interval.upper(), delta),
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
        endpoint.shift_i128(delta.checked_neg()?)
    }
}
