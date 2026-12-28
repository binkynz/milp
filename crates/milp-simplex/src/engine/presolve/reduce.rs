//! Reduction loop over working variable bounds, objective costs, and active rows.
//!
//! Row bounds are never shifted while reducing. A fixed variable stays in active rows at
//! its point value, and all feasibility/forcing tests run in exact [`Wide`] arithmetic,
//! while implied-bound tightening, dual-bound fixing, and singleton-column elimination
//! use exact `i128` / [`Value`] arithmetic with [`narrow_model_i64`] overflow checks.
//! Only [`Reducer::finish`] shifts row bounds and the objective offset into `i64`,
//! keeping any fixed variable whose substitution would leave that range.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec, Worklist};
use milp_core::util::{narrow_model_i64, u32_to_usize, usize_to_u64};
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::recovery::{Costs, LiftMode, Postsolve, Step, Tightened};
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

/// Exact `i128` running sum for one side of a row's implied activity.
#[derive(Clone, Copy, Debug)]
struct SideSum {
    sum: i128,
    missing: usize,
    only_idx: Option<usize>,
    overflow: bool,
}

impl SideSum {
    const ZERO: SideSum = SideSum {
        sum: 0,
        missing: 0,
        only_idx: None,
        overflow: false,
    };

    fn push(&mut self, idx: usize, term: Option<i128>) {
        let Some(value) = term else {
            self.missing = self.missing.saturating_add(1);
            self.only_idx = if self.missing == 1 { Some(idx) } else { None };
            return;
        };
        match self.sum.checked_add(value) {
            Some(next) => self.sum = next,
            None => self.overflow = true,
        }
    }

    fn rest_for(self, idx: usize, term: Option<i128>) -> Option<i128> {
        if self.overflow {
            return None;
        }
        match (self.missing, term) {
            (0, Some(value)) => self.sum.checked_sub(value),
            (1, None) if self.only_idx == Some(idx) => Some(self.sum),
            _ => None,
        }
    }

    fn replace(&mut self, old: Option<i128>, new: Option<i128>) -> bool {
        if self.overflow {
            return false;
        }
        match (old, new) {
            (Some(prev), Some(next)) => {
                let Some(updated) = self.sum.checked_sub(prev).and_then(|v| v.checked_add(next))
                else {
                    self.overflow = true;
                    return false;
                };
                self.sum = updated;
                true
            }
            (None, Some(next)) => {
                if self.missing > 1 {
                    return false;
                }
                let Some(updated) = self.sum.checked_add(next) else {
                    self.overflow = true;
                    return false;
                };
                self.sum = updated;
                self.missing = 0;
                self.only_idx = None;
                true
            }
            (Some(_) | None, None) => true,
        }
    }
}

/// Exact `i128` implied row activity accumulator for bound propagation.
struct RowActivity {
    lower: SideSum,
    upper: SideSum,
}

impl RowActivity {
    fn from_row(
        cols: &[LpCol],
        coeffs: &[i64],
        bounds: &IndexVec<LpCol, Interval<i64>>,
    ) -> Result<RowActivity, Error> {
        let mut lower = SideSum::ZERO;
        let mut upper = SideSum::ZERO;
        for (idx, (&col, &coeff)) in cols.iter().zip(coeffs).enumerate() {
            if coeff == 0 {
                continue;
            }
            let iv = bounds.get(col).copied().ok_or(Error::DimensionMismatch)?;
            let (lo_t, hi_t) = Self::entry_terms(coeff, iv);
            lower.push(idx, lo_t);
            upper.push(idx, hi_t);
        }
        Ok(RowActivity { lower, upper })
    }

    fn entry_terms(coeff: i64, iv: Interval<i64>) -> (Option<i128>, Option<i128>) {
        let a = i128::from(coeff);
        let mul = |ep: Endpoint<i64>| ep.finite().and_then(|v| a.checked_mul(i128::from(v)));
        if coeff > 0 {
            (mul(*iv.lower()), mul(*iv.upper()))
        } else {
            (mul(*iv.upper()), mul(*iv.lower()))
        }
    }

    fn exact_implied(rhs: i64, rest: i128, coeff: i64) -> Option<i64> {
        let a = i128::from(coeff);
        let num = i128::from(rhs).checked_sub(rest)?;
        if num.checked_rem(a)? != 0 {
            return None;
        }
        narrow_model_i64(num.checked_div(a)?)
    }
}

/// Exact rational interval bounding an active row's dual multiplier `y_row`.
#[derive(Clone, Copy, Debug)]
struct DualInterval {
    lower: Option<Value>,
    upper: Option<Value>,
}

impl DualInterval {
    fn from_row_bound(target: &Interval<i64>) -> DualInterval {
        let lower = target.upper().is_unbounded().then_some(Value::ZERO);
        let upper = target.lower().is_unbounded().then_some(Value::ZERO);
        DualInterval { lower, upper }
    }

    fn intersect_lower(&mut self, bound: Value) -> bool {
        if let Some(upper) = self.upper
            && bound > upper
        {
            return false;
        }
        self.lower = Some(self.lower.map_or(bound, |cur| cur.max(bound)));
        true
    }

    fn intersect_upper(&mut self, bound: Value) -> bool {
        if let Some(lower) = self.lower
            && bound < lower
        {
            return false;
        }
        self.upper = Some(self.upper.map_or(bound, |cur| cur.min(bound)));
        true
    }

    fn bound_for_coeff(&self, coeff: i64, want_lower: bool) -> Option<Value> {
        if (coeff > 0) == want_lower {
            self.lower
        } else {
            self.upper
        }
    }
}

/// Outcome of collecting exact dual bounds for one active row.
enum RowDualStatus {
    Ready,
    Unavailable,
    Stopped(StopKind),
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
    obj: IndexVec<LpCol, i64>,
    obj_offset: i64,
    eliminated: BitSet<LpCol>,
    steps: Vec<Step>,
    effort: u64,
}

impl<'m> Reducer<'m> {
    pub(super) fn new(model: &'m Model) -> Result<Reducer<'m>, Error> {
        let _ = TableKind::ModelRows.checked_len(model.row_count())?;
        let col_len = TableKind::ModelVars.checked_len(model.var_count())?;
        Ok(Reducer {
            model,
            bounds: model.bounds().clone(),
            obj: model.obj().clone(),
            obj_offset: model.obj_offset(),
            eliminated: BitSet::new(col_len),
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

    /// Returns `true` when no row was dropped, no column was eliminated, no step was
    /// recorded, and no variable is fixed.
    fn is_untouched(&self, scratch: &ReduceScratch) -> bool {
        u32_to_usize(scratch.active.count_ones()) == self.model.row_count()
            && self.eliminated.count_ones() == 0
            && self.steps.is_empty()
            && self.bounds.iter().all(|(_, iv)| !iv.is_fixed())
    }

    /// Returns the entry, variable, and row count of the input model.
    fn size(&self) -> u64 {
        let model = self.model;
        let lines = model.var_count().saturating_add(model.row_count());
        usize_to_u64(model.nnz().saturating_add(lines))
    }

    fn min_obj_coeff(&self, col: LpCol) -> Result<i64, Error> {
        let raw = self.obj.get(col).copied().ok_or(Error::DimensionMismatch)?;
        match self.model.sense() {
            ObjSense::Minimize => Ok(raw),
            ObjSense::Maximize => raw.checked_neg().ok_or(Error::InvalidCoefficient),
        }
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
                if let Some(stop) = self.visit_col(col, scratch, control)? {
                    return Ok(Verdict::Stopped(stop));
                }
            }
        }
        Ok(control
            .stop_reason()
            .map_or(Verdict::Settled, Verdict::Stopped))
    }

    /// Returns `true` when no rows remain or every non-eliminated variable is fixed.
    fn is_closed(&self, scratch: &ReduceScratch) -> bool {
        scratch.active.count_ones() == 0
            || self
                .bounds
                .iter()
                .all(|(col, iv)| self.eliminated.contains(col) || iv.is_fixed())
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
            if let Some(stop) = self.visit_col(col, scratch, control)? {
                return Ok(Verdict::Stopped(stop));
            }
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
            if !self.eliminated.contains(col) && !self.bound(col)?.is_fixed() {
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
        let mut is_singleton = true;
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if coeff == 0 || self.bound(col)?.is_fixed() {
                continue;
            }
            if open.replace((col, coeff)).is_some() {
                is_singleton = false;
                break;
            }
        }
        if is_singleton
            && let Some((col, coeff)) = open
            && self.absorb_singleton(row, col, coeff, scratch, control)?
        {
            return Ok(None);
        }
        self.tighten_from_row(row, scratch, control)
    }

    /// Tightens exact `i64` implied bounds for open variables in `row`, keeping `row` active.
    fn tighten_from_row(
        &mut self,
        row: LpRow,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<Value>, Error> {
        let target = *self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        if !target.lower().is_finite() && !target.upper().is_finite() {
            return Ok(None);
        }
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut activity = RowActivity::from_row(cols, coeffs, &self.bounds)?;

        for (idx, (&col, &coeff)) in cols.iter().zip(coeffs).enumerate() {
            if coeff == 0 {
                continue;
            }
            let current = self.bound(col)?;
            if current.is_fixed() {
                continue;
            }
            let (old_lo, old_hi) = RowActivity::entry_terms(coeff, current);
            let mut next = current;
            let sides = [
                (
                    BoundSide::Upper,
                    *target.upper(),
                    activity.lower.rest_for(idx, old_lo),
                ),
                (
                    BoundSide::Lower,
                    *target.lower(),
                    activity.upper.rest_for(idx, old_hi),
                ),
            ];
            for (row_side, endpoint, rest_opt) in sides {
                let (Endpoint::Finite(rhs), Some(rest)) = (endpoint, rest_opt) else {
                    continue;
                };
                let Some(implied) = RowActivity::exact_implied(rhs, rest, coeff) else {
                    continue;
                };
                let side = if (row_side == BoundSide::Upper) == (coeff > 0) {
                    BoundSide::Upper
                } else {
                    BoundSide::Lower
                };
                let is_tighter = match side {
                    BoundSide::Lower => Endpoint::Finite(implied).cmp_lower(next.lower()).is_gt(),
                    BoundSide::Upper => Endpoint::Finite(implied).cmp_upper(next.upper()).is_lt(),
                };
                if !is_tighter {
                    continue;
                }
                let Ok(updated) = next.tighten(side, Endpoint::Finite(implied)) else {
                    let y = if row_side == BoundSide::Upper {
                        Value::from_i64(-1)
                    } else {
                        Value::ONE
                    };
                    return Ok(Some(y));
                };
                next = updated;
                self.steps.push(Step::ImpliedBound {
                    row,
                    col,
                    coeff,
                    side,
                });
            }
            if next != current {
                self.set_bound(col, next, scratch, control)?;
                let (new_lo, new_hi) = RowActivity::entry_terms(coeff, next);
                if !activity.lower.replace(old_lo, new_lo)
                    || !activity.upper.replace(old_hi, new_hi)
                {
                    break;
                }
            }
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
            if coeff == 0 {
                continue;
            }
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

    /// Moves a row with one open variable into that variable's bounds when all finite sides
    /// are exact `i64`. Returns `true` when the row was absorbed and dropped.
    fn absorb_singleton(
        &mut self,
        row: LpRow,
        col: LpCol,
        coeff: i64,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        if coeff == 0 {
            return Ok(false);
        }
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut rest = Wide::ZERO;
        for (&other, &a) in cols.iter().zip(coeffs) {
            if other == col || a == 0 {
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
                Implied::Inexact => return Ok(false),
                Implied::Tighter(value) => {
                    next = next
                        .tighten(side, Endpoint::Finite(value))
                        .map_err(|_| Error::InvalidBound)?;
                    tightened = Some(Tightened::with(tightened, side));
                }
            }
        }
        let Some(tightened) = tightened else {
            self.drop_row(row, scratch)?;
            return Ok(true);
        };
        self.steps.push(Step::Singleton {
            row,
            col,
            coeff,
            tightened,
        });
        self.set_bound(col, next, scratch, control)?;
        self.drop_row(row, scratch)?;
        Ok(true)
    }

    /// Returns the sole active row and coefficient of `col`, if `col` is an active singleton.
    fn active_singleton_row(
        &self,
        col: LpCol,
        active: &BitSet<LpRow>,
    ) -> Result<Option<(LpRow, i64)>, Error> {
        let (rows, coeffs) = self.model.col(col).ok_or(Error::DimensionMismatch)?;
        let mut sole = None;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff == 0 || !active.contains(row) {
                continue;
            }
            if sole.replace((row, coeff)).is_some() {
                return Ok(None);
            }
        }
        Ok(sole)
    }

    /// Computes exact dual bounds on `row` from its primal bound signs and any active
    /// singleton column other than `exclude`.
    fn row_dual_bounds(
        &mut self,
        row: LpRow,
        exclude: LpCol,
        dual: &mut DualInterval,
        scratch: &ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<RowDualStatus, Error> {
        if let Some(stop) = control.stop_reason() {
            return Ok(RowDualStatus::Stopped(stop));
        }
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        self.charge(cols.len(), control);
        for (&other, &a) in cols.iter().zip(coeffs) {
            if other == exclude || a == 0 || self.eliminated.contains(other) {
                continue;
            }
            let iv = self.bound(other)?;
            if iv.is_fixed() || iv.is_bounded() {
                continue;
            }
            if self.active_singleton_row(other, &scratch.active)?.is_none() {
                continue;
            }
            let c_min = self.min_obj_coeff(other)?;
            let Some(ratio) =
                Value::from_i128(i128::from(c_min)).checked_div(&Value::from_i128(i128::from(a)))
            else {
                continue;
            };
            if iv.upper().is_unbounded() {
                let ok = if a > 0 {
                    dual.intersect_upper(ratio)
                } else {
                    dual.intersect_lower(ratio)
                };
                if !ok {
                    return Ok(RowDualStatus::Unavailable);
                }
            }
            if iv.lower().is_unbounded() {
                let ok = if a > 0 {
                    dual.intersect_lower(ratio)
                } else {
                    dual.intersect_upper(ratio)
                };
                if !ok {
                    return Ok(RowDualStatus::Unavailable);
                }
            }
        }
        Ok(RowDualStatus::Ready)
    }

    /// Tries exact dual-bound-based variable fixing using row signs and singleton columns.
    fn try_dual_bound_fix(
        &mut self,
        col: LpCol,
        interval: Interval<i64>,
        cost: i64,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let mut rc_lo = interval
            .lower()
            .is_finite()
            .then_some(Value::from_i64(cost));
        let mut rc_hi = interval
            .upper()
            .is_finite()
            .then_some(Value::from_i64(cost));
        if rc_lo.is_none() && rc_hi.is_none() {
            return Ok(None);
        }
        let (rows, coeffs) = self.model.col(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff == 0 || !scratch.active.contains(row) {
                continue;
            }
            let target = self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let mut dual = DualInterval::from_row_bound(target);
            let need_lo = rc_lo.is_some() && dual.bound_for_coeff(coeff, false).is_none();
            let need_hi = rc_hi.is_some() && dual.bound_for_coeff(coeff, true).is_none();
            if need_lo || need_hi {
                match self.row_dual_bounds(row, col, &mut dual, scratch, control)? {
                    RowDualStatus::Ready => {}
                    RowDualStatus::Unavailable => return Ok(None),
                    RowDualStatus::Stopped(stop) => return Ok(Some(stop)),
                }
            }
            let a = Value::from_i64(coeff);
            rc_lo = rc_lo
                .zip(dual.bound_for_coeff(coeff, false))
                .and_then(|(acc, bound)| a.checked_mul(&bound).and_then(|t| acc.checked_sub(&t)));
            rc_hi = rc_hi
                .zip(dual.bound_for_coeff(coeff, true))
                .and_then(|(acc, bound)| a.checked_mul(&bound).and_then(|t| acc.checked_sub(&t)));
            if rc_lo.is_none() && rc_hi.is_none() {
                return Ok(None);
            }
        }
        if let (Some(lo_rc), Some(lo_val)) = (rc_lo, interval.lower().finite())
            && lo_rc >= Value::ZERO
        {
            self.set_bound(col, Interval::point(lo_val), scratch, control)?;
            return Ok(None);
        }
        if let (Some(hi_rc), Some(hi_val)) = (rc_hi, interval.upper().finite())
            && hi_rc <= Value::ZERO
        {
            self.set_bound(col, Interval::point(hi_val), scratch, control)?;
        }
        Ok(None)
    }

    /// Checks in exact `i128` arithmetic whether `coeff * col + rest == rhs` implies `interval`.
    fn is_implied_free(
        &self,
        row: LpRow,
        col: LpCol,
        coeff: i64,
        rhs: i64,
        interval: Interval<i64>,
    ) -> Result<bool, Error> {
        if interval.lower().is_unbounded() && interval.upper().is_unbounded() {
            return Ok(true);
        }
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut rest_lo = Some(0_i128);
        let mut rest_hi = Some(0_i128);
        for (&other, &a) in cols.iter().zip(coeffs) {
            if other == col || a == 0 {
                continue;
            }
            let iv = self.bound(other)?;
            let (lo_t, hi_t) = RowActivity::entry_terms(a, iv);
            rest_lo = rest_lo.zip(lo_t).and_then(|(s, t)| s.checked_add(t));
            rest_hi = rest_hi.zip(hi_t).and_then(|(s, t)| s.checked_add(t));
        }
        let a = i128::from(coeff);
        let rhs_i = i128::from(rhs);
        if let Endpoint::Finite(lj) = *interval.lower() {
            let Some(bound) = a.checked_mul(i128::from(lj)) else {
                return Ok(false);
            };
            let ok = if coeff > 0 {
                rest_hi
                    .and_then(|hi| rhs_i.checked_sub(hi))
                    .is_some_and(|lhs| lhs >= bound)
            } else {
                rest_lo
                    .and_then(|lo| rhs_i.checked_sub(lo))
                    .is_some_and(|lhs| lhs <= bound)
            };
            if !ok {
                return Ok(false);
            }
        }
        if let Endpoint::Finite(uj) = *interval.upper() {
            let Some(bound) = a.checked_mul(i128::from(uj)) else {
                return Ok(false);
            };
            let ok = if coeff > 0 {
                rest_lo
                    .and_then(|lo| rhs_i.checked_sub(lo))
                    .is_some_and(|lhs| lhs <= bound)
            } else {
                rest_hi
                    .and_then(|hi| rhs_i.checked_sub(hi))
                    .is_some_and(|lhs| lhs >= bound)
            };
            if !ok {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Eliminates a free or implied-free singleton column together with its sole active row
    /// when exact `i64` objective substitution succeeds.
    fn try_singleton_col(
        &mut self,
        col: LpCol,
        row: LpRow,
        coeff: i64,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        if let Some(stop) = control.stop_reason() {
            return Ok(Some(stop));
        }
        let (cols, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
        self.charge(cols.len(), control);
        let mut has_other_open = false;
        for (&other, &a_rk) in cols.iter().zip(coeffs) {
            if other != col && a_rk != 0 && !self.bound(other)?.is_fixed() {
                has_other_open = true;
                break;
            }
        }
        if !has_other_open {
            return Ok(None);
        }
        let obj_col = self.obj.get(col).copied().ok_or(Error::DimensionMismatch)?;
        let c_min = self.min_obj_coeff(col)?;
        let a = i128::from(coeff);
        if i128::from(c_min).checked_rem(a) != Some(0) {
            return Ok(None);
        }
        let Some(y_min) = narrow_model_i64(i128::from(c_min) / a) else {
            return Ok(None);
        };
        let Some(y_mod) = narrow_model_i64(i128::from(obj_col) / a) else {
            return Ok(None);
        };
        let row_bound = *self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        let side = if y_min > 0 {
            BoundSide::Lower
        } else if y_min < 0 {
            BoundSide::Upper
        } else if row_bound.lower().is_finite() {
            BoundSide::Lower
        } else if row_bound.upper().is_finite() {
            BoundSide::Upper
        } else {
            return Ok(None);
        };
        let Some(rhs) = row_bound.side(side).finite() else {
            return Ok(None);
        };
        if !self.is_implied_free(row, col, coeff, rhs, self.bound(col)?)? {
            return Ok(None);
        }
        let y_mod_i = i128::from(y_mod);
        let Some(rhs_term) = y_mod_i.checked_mul(i128::from(rhs)) else {
            return Ok(None);
        };
        let Some(next_offset) = i128::from(self.obj_offset)
            .checked_add(rhs_term)
            .and_then(narrow_model_i64)
        else {
            return Ok(None);
        };
        let mut updates: Vec<(LpCol, i64)> = Vec::with_capacity(cols.len());
        for (&other, &a_rk) in cols.iter().zip(coeffs) {
            if other == col || a_rk == 0 {
                continue;
            }
            let cur_c = self
                .obj
                .get(other)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let Some(term) = y_mod_i.checked_mul(i128::from(a_rk)) else {
                return Ok(None);
            };
            let Some(next_c) = i128::from(cur_c)
                .checked_sub(term)
                .and_then(narrow_model_i64)
            else {
                return Ok(None);
            };
            updates.push((other, next_c));
        }
        self.obj_offset = next_offset;
        for (other, next_c) in updates {
            *self.obj.get_mut(other).ok_or(Error::DimensionMismatch)? = next_c;
        }
        self.steps.push(Step::SingletonCol {
            row,
            col,
            coeff,
            side,
            y_min,
        });
        let _ = self.eliminated.insert(col);
        self.drop_row(row, scratch)?;
        Ok(None)
    }

    /// Fixes `col` when dual bounds allow it, or eliminates a free/implied-free singleton column.
    fn visit_col(
        &mut self,
        col: LpCol,
        scratch: &mut ReduceScratch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        if self.eliminated.contains(col) {
            return Ok(None);
        }
        let interval = self.bound(col)?;
        if interval.is_fixed() {
            return Ok(None);
        }
        let model = self.model;
        let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
        self.charge(rows.len(), control);
        let cost = self.min_obj_coeff(col)?;

        let mut active_count = 0_usize;
        let mut sole_entry = None;
        let mut down = cost >= 0;
        let mut up = cost <= 0;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff == 0 || !scratch.active.contains(row) {
                continue;
            }
            active_count = active_count.saturating_add(1);
            sole_entry = Some((row, coeff));
            let target = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let (falling, rising) = if coeff > 0 {
                (target.lower(), target.upper())
            } else {
                (target.upper(), target.lower())
            };
            down &= falling.is_unbounded();
            up &= rising.is_unbounded();
        }

        let value = if active_count == 0 && cost == 0 {
            Some(Self::resting_value(&interval))
        } else {
            let at_lower = interval.lower().finite().filter(|_| down);
            at_lower.or_else(|| interval.upper().finite().filter(|_| up))
        };
        if let Some(value) = value {
            self.set_bound(col, Interval::point(value), scratch, control)?;
            return Ok(None);
        }
        if active_count == 0 {
            return Ok(None);
        }
        if let Some(stop) = self.try_dual_bound_fix(col, interval, cost, scratch, control)? {
            return Ok(Some(stop));
        }
        if self.bound(col)?.is_fixed() {
            return Ok(None);
        }
        if active_count == 1
            && let Some((row, coeff)) = sole_entry
        {
            return self.try_singleton_col(col, row, coeff, scratch, control);
        }
        Ok(None)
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
    /// Every non-eliminated variable is fixed or improves forever toward an unbounded side.
    fn resolve(&self) -> Result<Outcome, Error> {
        let mut point: IndexVec<LpCol, CertValue> = IndexVec::with_capacity(self.bounds.len());
        let mut ray = None;
        for (col, interval) in self.bounds.iter() {
            if self.eliminated.contains(col) {
                let _ = point.push(CertValue::ZERO)?;
                continue;
            }
            let _ = point.push(CertValue::from_i64(Self::resting_value(interval)))?;
            if !interval.is_fixed() && ray.is_none() {
                ray = Some(col);
            }
        }
        Step::lift_singleton_cols(&self.steps, self.model, &mut point, LiftMode::Primal)?;
        if let Some(col) = ray {
            let cost = self.min_obj_coeff(col)?;
            let mut dir: IndexVec<LpCol, CertValue> = IndexVec::new();
            dir.fill(self.bounds.len(), CertValue::ZERO);
            *dir.get_mut(col).ok_or(Error::DimensionMismatch)? =
                CertValue::from_i64(-cost.signum());
            Step::lift_singleton_cols(&self.steps, self.model, &mut dir, LiftMode::Ray)?;
            let nonzeros: Vec<(LpCol, CertValue)> = dir
                .iter()
                .filter(|(_, d)| !d.is_zero())
                .map(|(c, d)| (c, d.clone()))
                .collect();
            return UnboundedRayCertificate::verify_exact(self.model, &point, &nonzeros)
                .map(Outcome::Unbounded);
        }
        let mut dual: IndexVec<LpRow, CertValue> = IndexVec::new();
        dual.fill(self.model.row_count(), CertValue::ZERO);
        Step::replay(&self.steps, self.model, &mut dual, Costs::Objective)?;
        OptimalityCertificate::verify_exact(self.model, point, dual).map(Outcome::Optimal)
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
            obj_offset: self.obj_offset,
        };
        let mut builder = Model::builder().with_sense(model.sense());
        let mut fixed: Vec<(LpCol, i64)> = Vec::new();
        let mut cols: IndexVec<ReducedCol, LpCol> = IndexVec::new();
        let mut col_handles: Vec<LpCol> = Vec::new();
        for col in model.bounds().keys() {
            if self.eliminated.contains(col) {
                continue;
            }
            if let Some(stop) = control.stop_reason() {
                return Ok(Outcome::Stopped(stop));
            }
            let (col_rows, _) = model.col(col).ok_or(Error::DimensionMismatch)?;
            self.charge(col_rows.len(), control);
            let interval = self.bound(col)?;
            let obj = self.obj.get(col).copied().ok_or(Error::DimensionMismatch)?;
            if let (true, Endpoint::Finite(value)) = (interval.is_fixed(), *interval.lower())
                && shifted.substitute(model, &scratch.active, col, value, obj)?
            {
                fixed.push((col, value));
                continue;
            }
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
        obj: i64,
    ) -> Result<bool, Error> {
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
