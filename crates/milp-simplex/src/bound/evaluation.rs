//! Safe dual bound from any multipliers.
//!
//! Evaluated exactly in integers over a power-of-two denominator (i128 with a 384-bit fallback) instead of directed rounding; overflow gives no bound, never a wrong one.
//!
//! # References
//!
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

mod by_row;
pub(crate) mod pricing;

use milp_core::index::{self, Key as _};
use milp_exact::{value, wide};

use crate::bound::{correction, effort, listing, multiplier, repair};
use crate::model::{self, column};
use crate::{counter, session, slot, state};

// The exact value of Σ_i min(Y_i L_i, Y_i U_i) + Σ_j min(R_j l_j, R_j u_j) with R = 2^E c − Aᵀ Y,
// for multipliers brought to the common denominator 2^E. Weak duality makes it a lower bound
// on cᵀx for any multipliers, so only its arithmetic has to be exact. Each column's sum runs in
// i128 while it fits and in 384 bits after, so 0/1 columns stay on the fast path, and so does
// each term of the total (`wide::Total`); the result, or the overflow, is the same either way.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Evaluation {
    scaled: index::Vec<slot::Row, i128>,
    costs: index::Vec<slot::Var, i64>,
    // Every reduced cost where `held` says so: in i128 as most evaluations leave them, or in 384
    // bits.
    sums: index::Vec<slot::Var, i128>,
    reduced: index::Vec<slot::Var, wide::Wide>,
    held: Held,
    common: u16,
    // The multipliers behind the last bound, when it was corrected.
    correction: Option<correction::Correction>,
    // The wide pass's multipliers behind the last bound, when it was corrected there and its
    // multipliers leave 384 bits or its value was floored; kept as built without the reduced
    // costs, dropped at the next evaluation.
    widened: Option<listing::Widened>,
    // What the last bound's correction did, whether it held or not; nothing when it ran none.
    effort: effort::Effort,
}

// Which table the last pass over the columns filled with every reduced cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    // Neither: a pass that stopped at a steering side, a width or a spent budget leaves an earlier
    // evaluation's after it.
    Neither,
    Sums,
    Reduced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorrectionPolicy {
    Allow,
    Skip,
    // Steps on the multipliers' own grids first, for a caller that does not need the optimum's
    // value exactly, and the correction where they give none.
    Repair,
}

// What an exact evaluation gave: the value of the rounded multipliers, the value after the
// correction that keeps every reduced cost off a steering side, an overflow of the 384-bit sum,
// no bound at all because a reduced cost picked a steering side, where the side's true value is
// −∞, or that same −∞ after the correction was tried and could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reading {
    Value(value::Value),
    Corrected(value::Value),
    Overflow,
    Unbounded,
    Refused,
}

impl Evaluation {
    // Within the magnitude limits the common exponent and per-row shift stay well below this bound;
    // anything larger is a broken scale, reported as an overflow.
    const LARGEST_SHIFT: u32 = 126;

    pub(crate) fn new(rows: u32, columns: u32) -> Evaluation {
        let mut scaled = index::Vec::new();
        scaled.fill(rows, 0);
        let mut costs = index::Vec::new();
        costs.fill(columns, 0);
        let mut sums = index::Vec::new();
        sums.fill(columns, 0);
        let mut reduced = index::Vec::new();
        reduced.fill(columns, wide::Wide::ZERO);

        Evaluation {
            scaled,
            costs,
            sums,
            reduced,
            held: Held::Neither,
            common: 0,
            correction: None,
            widened: None,
            effort: effort::Effort::default(),
        }
    }

    // R_j of the last evaluation, over the same denominator as its value; none where its pass over
    // the columns stopped early.
    pub(crate) fn reduced(&self, var: slot::Var) -> Option<value::Value> {
        let reduced = match self.held {
            Held::Neither => return None,
            Held::Sums => wide::Wide::from_i128(*self.sums.get(var)?),
            Held::Reduced => *self.reduced.get(var)?,
        };
        Some(value::Value::new(reduced, self.common))
    }

    // `boxes` holds every variable's box in model units, logicals after the structurals; an
    // overflow when the exact sum leaves the 384-bit range, and no bound when a nonzero R_j picks
    // a side of its column that steers in force, whose true side is −∞. A column side steers in
    // force only while `boxes` holds its built value: a side a caller moved is a side of this LP.
    // The multipliers never pick a steering side of a row once `Multipliers::clamp` zeroed those;
    // any that still did would give no bound either.
    pub(crate) fn evaluate(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        objective: &[(slot::Var, i64)],
    ) -> Reading {
        self.effort = effort::Effort::default();
        self.widened = None;
        self.sum(multipliers, model, boxes, objective)
            .unwrap_or(Reading::Overflow)
    }

    // `evaluate` for a bound: where a reduced cost picks a steering side of its column, the
    // multipliers are corrected so that none does, and the corrected bound is read, or none
    // when no correction is found. A certificate's evaluation is never corrected: a Farkas ray
    // is proved or not as it was rounded. What the correction did, held or refused, is kept for
    // `effort`.
    pub(crate) fn evaluate_bound(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
    ) -> Reading {
        self.evaluate_bound_with(
            multipliers,
            model,
            (boxes, rows),
            objective,
            CorrectionPolicy::Allow,
        )
    }

    // `evaluate_bound` parameterized by whether free-column correction is permitted when a
    // reduced cost picks a steering side.
    pub(crate) fn evaluate_bound_with(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
        correction: CorrectionPolicy,
    ) -> Reading {
        self.evaluate_bound_with_budget(
            multipliers,
            model,
            (boxes, rows),
            objective,
            correction,
            None,
        )
    }

    // `evaluate_bound_with` bounded deterministically by an optional prefix-invariant planning
    // budget on correction work.
    pub(crate) fn evaluate_bound_with_budget(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
        correction: CorrectionPolicy,
        budget: Option<effort::Budget>,
    ) -> Reading {
        self.correction = None;
        let reading = self.evaluate(multipliers, model, boxes, objective);
        if reading != Reading::Unbounded
            || multipliers.lean_on_steering(model)
            || correction != CorrectionPolicy::Allow
        {
            return reading;
        }

        let mut effort = effort::Effort::default();
        let steering = model.column_steering_in_force(boxes);
        let reading =
            self.corrected_with_budget(model, (boxes, rows), &steering, &mut effort, budget);
        self.effort = effort;
        reading
    }

    // `evaluate_bound_with_budget` that first steps the multipliers along their own grids where a
    // reduced cost picks a steering side, and corrects them as `Allow` does where no steps are
    // found. The stepped bound lies a few grid units below the corrected one, but its multipliers
    // stay dyadic and it costs no rational arithmetic.
    pub(crate) fn evaluate_bound_repaired(
        &mut self,
        multipliers: &mut multiplier::Multipliers,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
        budget: Option<effort::Budget>,
    ) -> Result<Reading, session::InvariantError> {
        self.correction = None;
        let reading = self.evaluate(multipliers, model, boxes, objective);
        if reading != Reading::Unbounded || multipliers.lean_on_steering(model) {
            return Ok(reading);
        }

        let mut effort = effort::Effort::default();
        let steering = model.column_steering_in_force(boxes);
        let steps = self
            .reduce_with_budget(model, &mut effort, (model.pass(), budget))
            .and_then(|()| self.as_evaluated_pricing())
            .and_then(|pricing| {
                repair::Repair {
                    model,
                    multipliers,
                    reduced: pricing.reduced(),
                    common: pricing.common(),
                    steering: &steering,
                    rows,
                }
                .steps(&mut effort, budget)
            });
        if let Some(steps) = steps
            && multipliers.step(steps.iter().copied())?
        {
            // The bound rests on this evaluation alone, never on how the steps were found.
            effort.passed(model.pass().count());
            let reading = self.evaluate(multipliers, model, boxes, objective);
            if matches!(reading, Reading::Value(_)) {
                self.effort = effort;
                return Ok(reading);
            }
            multipliers.step(steps.iter().map(|&(row, step)| (row, -step)))?;
            effort.passed(model.pass().count());
            self.evaluate(multipliers, model, boxes, objective);
        }

        let reading =
            self.corrected_with_budget(model, (boxes, rows), &steering, &mut effort, budget);
        self.effort = effort;
        Ok(reading)
    }

    // What the last bound's correction did; nothing for a bound that ran none. A refused bound's
    // cause is its refusal: a steering side picked again, the reduced costs leaving 384 bits, or
    // what the wide pass ended on.
    pub(crate) fn effort(&self) -> effort::Effort {
        self.effort
    }

    // Y and every R_j exactly over 2^E for multipliers no clamp leaves on a steering side of a
    // row, whatever sides the reduced costs pick: an interior dual point's check reads every one.
    // None where the sum leaves its range. `effort` gains the reduced costs' pass.
    pub(crate) fn exact_with_budget(
        &mut self,
        multipliers: &multiplier::Multipliers,
        (model, boxes): (&model::Model, &index::Vec<slot::Var, column::Bounds>),
        objective: &[(slot::Var, i64)],
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<()> {
        if budget.is_some_and(|b| b.exceeded(counter::Pass::NONE, effort)) {
            effort.refuse(effort::Refusal::Allowance);
            return None;
        }
        if multipliers.lean_on_steering(model) {
            return None;
        }
        if self.evaluate(multipliers, model, boxes, objective) == Reading::Overflow {
            return None;
        }
        self.reduce_with_budget(model, effort, (counter::Pass::NONE, budget))
    }

    // Y and every R_j of the last evaluation: as its last pass left them, or recomputed where that
    // pass stopped early, as a correction its budget ended does; none where one leaves 384 bits.
    pub(crate) fn whole(
        &self,
        model: &model::Model,
        effort: &mut effort::Effort,
    ) -> Option<pricing::WholePricing<'_>> {
        let grid = match self.held {
            Held::Reduced => {
                return self.as_evaluated_pricing().map(pricing::WholePricing::Kept);
            }
            Held::Sums => {
                let mut reduced = index::Vec::new();
                for &sum in self.sums.values() {
                    reduced.push(wide::Wide::from_i128(sum));
                }
                pricing::CoarserGrid {
                    scaled: self.scaled.clone(),
                    reduced,
                    exponent: self.common,
                }
            }
            Held::Neither => self.coarser(model, 0, effort)?,
        };
        Some(pricing::WholePricing::Rebuilt(grid))
    }

    // Y and every R_j over 2^E as a finished `reduce_with_budget` left them; `whole` gives those of
    // an evaluation alone, which mostly leaves them in i128.
    pub(crate) fn as_evaluated_pricing(&self) -> Option<pricing::EvaluatedPricing<'_>> {
        (self.held == Held::Reduced).then_some(pricing::EvaluatedPricing {
            scaled: &self.scaled,
            reduced: &self.reduced,
            common: self.common,
        })
    }

    // Y over 2^E of the last evaluation, with E.
    pub(crate) fn multipliers(&self) -> (&index::Vec<slot::Row, i128>, u16) {
        (&self.scaled, self.common)
    }

    // Y on the grid 2^(E − shift), each truncated toward zero so no sign flips and a zeroed
    // multiplier stays zero, with R recomputed exactly over it and that exponent; none where E
    // is below the shift or a reduced cost leaves 384 bits. The last evaluation is untouched.
    // `effort` gains each multiplier, column and nonzero read.
    pub(crate) fn coarser(
        &self,
        model: &model::Model,
        shift: u16,
        effort: &mut effort::Effort,
    ) -> Option<pricing::CoarserGrid> {
        let common = self.common.checked_sub(shift)?;
        let divisor = 1_i128.checked_shl(u32::from(shift))?;
        effort.passed(u64::try_from(self.scaled.values().len()).ok()?);
        let mut scaled = index::Vec::new();
        for &value in self.scaled.values() {
            scaled.push(value / divisor);
        }

        let unit = 1_i128.checked_shl(u32::from(common))?;
        let columns = model.by_column();
        let mut reduced = index::Vec::new();
        for (column, &cost) in (0_u32..).zip(self.costs.values()) {
            effort.passed(Evaluation::visited(columns.length(column)?));
            let entries = columns.line_slices(column)?;
            reduced.push(
                match Evaluation::narrow_reduced_cost(cost, unit, entries, scaled.values()) {
                    Some(value) => wide::Wide::from_i128(value),
                    None => {
                        Evaluation::wide_reduced_cost(cost, unit, columns.line(column)?, &scaled)?
                    }
                },
            );
        }
        Some(pricing::CoarserGrid {
            scaled,
            reduced,
            exponent: common,
        })
    }

    // The multipliers behind the last bound, when it was corrected.
    pub(crate) fn correction(&self) -> Option<&correction::Correction> {
        self.correction.as_ref()
    }

    // The wide pass's multipliers behind the last bound, when it was corrected there and its
    // multipliers leave 384 bits or its value was floored.
    pub(crate) fn widened(&self) -> Option<&listing::Widened> {
        self.widened.as_ref()
    }

    // The bound after the correction, or none; `steering` holds the column sides that steer in
    // force over `boxes`.
    fn corrected_with_budget(
        &mut self,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        steering: &index::Vec<slot::Var, column::Steering>,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Reading {
        let model_pass = model.pass();
        if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
            effort.refuse(effort::Refusal::Allowance);
            return Reading::Refused;
        }
        if self
            .reduce_with_budget(model, effort, (model_pass, budget))
            .is_none()
        {
            if effort.refusal() != Some(effort::Refusal::Allowance) {
                effort.refuse(effort::Refusal::Width);
            }
            return Reading::Refused;
        }
        if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
            effort.refuse(effort::Refusal::Allowance);
            return Reading::Refused;
        }

        let Some(pricing) = self.as_evaluated_pricing() else {
            effort.refuse(effort::Refusal::Width);
            return Reading::Refused;
        };
        match correction::Corrector::bound(
            (self, pricing),
            model,
            (boxes, rows),
            steering,
            effort,
            budget,
        ) {
            Some((value, correction, widened)) => {
                self.correction = correction;
                self.widened = widened;
                Reading::Corrected(value)
            }
            None => Reading::Refused,
        }
    }

    // Every R_j over the rows and costs the last `sum` brought to the common denominator, which
    // stops at the first column that picks a steering side; `effort` gains each column and
    // nonzero read.
    fn reduce_with_budget(
        &mut self,
        model: &model::Model,
        effort: &mut effort::Effort,
        (model_pass, budget): (crate::counter::Pass, Option<effort::Budget>),
    ) -> Option<()> {
        self.held = Held::Neither;
        let unit = 1_i128.checked_shl(u32::from(self.common))?;
        let columns = model.by_column();
        for ((column, reduced), &cost) in self
            .reduced
            .values_mut()
            .iter_mut()
            .enumerate()
            .zip(self.costs.values())
        {
            if (column & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let column = u32::try_from(column).ok()?;
            effort.passed(Evaluation::visited(columns.length(column)?));
            let entries = columns.line_slices(column)?;
            *reduced =
                match Evaluation::narrow_reduced_cost(cost, unit, entries, self.scaled.values()) {
                    Some(value) => wide::Wide::from_i128(value),
                    None => Evaluation::wide_reduced_cost(
                        cost,
                        unit,
                        columns.line(column)?,
                        &self.scaled,
                    )?,
                };
        }
        self.held = Held::Reduced;
        Some(())
    }

    // `evaluate`'s sum, with none for an overflow.
    fn sum(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        objective: &[(slot::Var, i64)],
    ) -> Option<Reading> {
        self.held = Held::Neither;
        let common = multipliers
            .terms()
            .map(|(_, _, exponent)| exponent)
            .max()
            .unwrap_or(0)
            .max(0);
        let common = u32::try_from(common)
            .ok()
            .filter(|&common| common <= Evaluation::LARGEST_SHIFT)?;
        self.common = u16::try_from(common).ok()?;
        if model.steered() && multipliers.lean_on_steering(model) {
            return Some(Reading::Unbounded);
        }

        let mut total = self.rows(multipliers, model, boxes, common)?;

        self.costs.values_mut().fill(0);
        for &(var, cost) in objective {
            *self.costs.get_mut(var)? = cost;
        }

        let unit = 1_i128 << common;
        let by_row = by_row::reduce(
            &mut self.sums,
            (objective, common),
            model.by_row(),
            self.scaled.values(),
        );
        let (unbounded, held) = match by_row {
            Some(()) => (self.columns_summed(&mut total, model, boxes)?, Held::Sums),
            None => (
                self.columns_apart(&mut total, model, boxes, unit)?,
                Held::Reduced,
            ),
        };
        if unbounded {
            return Some(Reading::Unbounded);
        }
        self.held = held;
        let total = total.value()?;

        Some(Reading::Value(value::Value::new(total, self.common)))
    }

    // Adds the columns' part of the bound from the reduced costs `by_row::reduce` left in `sums`;
    // true where one picks a side that steers in force.
    fn columns_summed(
        &self,
        total: &mut wide::Total,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
    ) -> Option<bool> {
        let steered = model.steered();
        let built = (model.column_steering(), model.boxes());
        for ((slot, &value), &bounds) in (0_u32..).zip(self.sums.values()).zip(boxes.values()) {
            if steered && Evaluation::unbounded(built, (slot, bounds), value.cmp(&0)) {
                return Some(true);
            }
            Evaluation::add(total, value, bounds)?;
        }
        Some(false)
    }

    // `columns_summed` with each column's sum taken apart, in 384 bits where it leaves i128.
    fn columns_apart(
        &mut self,
        total: &mut wide::Total,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        unit: i128,
    ) -> Option<bool> {
        let columns = model.by_column();
        let steered = model.steered();
        let built = (model.column_steering(), model.boxes());
        for (((slot, reduced), &cost), &bounds) in (0_u32..)
            .zip(self.reduced.values_mut())
            .zip(self.costs.values())
            .zip(boxes.values())
        {
            let entries = columns.line_slices(slot)?;
            match Evaluation::narrow_reduced_cost(cost, unit, entries, self.scaled.values()) {
                Some(value) => {
                    *reduced = wide::Wide::from_i128(value);
                    if steered && Evaluation::unbounded(built, (slot, bounds), value.cmp(&0)) {
                        return Some(true);
                    }
                    Evaluation::add(total, value, bounds)?;
                }
                None => {
                    *reduced = Evaluation::wide_reduced_cost(
                        cost,
                        unit,
                        columns.line(slot)?,
                        &self.scaled,
                    )?;
                    if steered && Evaluation::unbounded(built, (slot, bounds), reduced.signum()) {
                        return Some(true);
                    }
                    total.add_wide(Evaluation::term(*reduced, bounds)?)?;
                }
            }
        }
        Some(false)
    }

    // A column and its nonzeros.
    fn visited(length: usize) -> u64 {
        u64::try_from(length).map_or(u64::MAX, |length| length.saturating_add(1))
    }

    // Whether a reduced cost of this sign picks a side of the column in `slot` that steers in
    // force over its box `now`, from the built flags and boxes. Only a steered model's columns
    // come here, so the derivation costs nothing elsewhere.
    fn unbounded(
        (steering, built): (
            &index::Vec<slot::Var, column::Steering>,
            &index::Vec<slot::Var, column::Bounds>,
        ),
        (slot, now): (u32, column::Bounds),
        sign: std::cmp::Ordering,
    ) -> bool {
        let var = slot::Var::from_slot(slot);
        steering.get(var).is_some_and(|&steering| {
            built
                .get(var)
                .map_or(steering, |&built| steering.in_force(built, now))
                .picked(sign)
        })
    }

    // Brings every multiplier to the common denominator and sums the rows' part of the bound.
    fn rows(
        &mut self,
        multipliers: &multiplier::Multipliers,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        common: u32,
    ) -> Option<wide::Total> {
        let mut total = wide::Total::ZERO;

        for ((row, rounded, exponent), scaled) in multipliers.terms().zip(self.scaled.values_mut())
        {
            let shift = u32::try_from(i64::from(common) - i64::from(exponent))
                .ok()
                .filter(|&shift| shift <= Evaluation::LARGEST_SHIFT)?;
            if rounded == 0 {
                *scaled = 0;
                continue;
            }
            let logical = u32::try_from(row.slot())
                .ok()?
                .checked_add(model.columns())
                .map(slot::Var::from_slot)?;
            let &bounds = boxes.get(logical)?;
            let value = i128::from(rounded).checked_mul(1_i128 << shift)?;

            Evaluation::add(&mut total, value, bounds)?;
            *scaled = value;
        }
        Some(total)
    }

    // The total with min(v·lower, v·upper) added, in i128 when the product fits. Inlined into
    // the loops over rows and columns, so each term takes no call and no taken branch on its
    // common path.
    #[inline(always)]
    fn add(total: &mut wide::Total, value: i128, bounds: column::Bounds) -> Option<()> {
        if value == 0 {
            return Some(());
        }
        let bound = if value < 0 {
            bounds.upper()
        } else {
            bounds.lower()
        };
        if bound == 0 {
            return Some(());
        }

        match wide::Narrow::product(bound, value) {
            Some(product) => total.add(product),
            None => Evaluation::add_term(total, value, bounds),
        }
    }

    // `add`'s rare case, a product past i128, out of line.
    #[cold]
    #[inline(never)]
    fn add_term(total: &mut wide::Total, value: i128, bounds: column::Bounds) -> Option<()> {
        total.add_wide(Evaluation::term(wide::Wide::from_i128(value), bounds)?)
    }

    // R_j = 2^E c_j − Σ_i a_ij Y_i in i128, or none when a product or a partial sum leaves it.
    #[inline]
    fn narrow_reduced_cost(
        cost: i64,
        unit: i128,
        (rows, coeffs): (&[slot::Row], &[i64]),
        scaled: &[i128],
    ) -> Option<i128> {
        let mut sum = if cost == 0 {
            0_i128
        } else {
            i128::from(cost).checked_mul(unit)?
        };
        for (&row, &value) in rows.iter().zip(coeffs) {
            let y = *scaled.get(row.slot())?;
            if y == 0 {
                continue;
            }
            sum = match value {
                1 => sum.checked_sub(y)?,
                -1 => sum.checked_add(y)?,
                _ => sum.checked_sub(wide::Narrow::product(value, y)?)?,
            };
        }
        Some(sum)
    }

    // The same R_j in 384 bits, for a column whose sum leaves i128.
    fn wide_reduced_cost(
        cost: i64,
        unit: i128,
        mut entries: impl Iterator<Item = (slot::Row, i64)>,
        scaled: &index::Vec<slot::Row, i128>,
    ) -> Option<wide::Wide> {
        entries.try_fold(
            wide::Wide::from_i128(i128::from(cost)).checked_mul_i128(unit)?,
            |sum, (row, value)| {
                sum.checked_sub(
                    wide::Wide::from_i128(*scaled.get(row)?).checked_mul_i128(i128::from(value))?,
                )
            },
        )
    }

    // min(v·lower, v·upper).
    fn term(value: wide::Wide, bounds: column::Bounds) -> Option<wide::Wide> {
        let bound = if value.is_negative() {
            bounds.upper()
        } else {
            bounds.lower()
        };

        value.checked_mul_i128(i128::from(bound))
    }
}

impl Reading {
    pub(crate) fn value(self) -> Option<value::Value> {
        match self {
            Reading::Value(value) | Reading::Corrected(value) => Some(value),
            Reading::Overflow | Reading::Unbounded | Reading::Refused => None,
        }
    }
}
