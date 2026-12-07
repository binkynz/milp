//! Store exact integer and scaled variable boxes beside per-variable strict primal allowances and deactivate rows by widening their logical's box to the activity range so rows leave without renumbering.

use crate::index::{self, Key as _};
use crate::model::{self, activity, column, row};
use crate::sparse::bitmap;
use crate::state::partition;
use crate::{engine, scale, slot};

// Each variable's box in model units, and the same box in the scaled units the iterations use.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Domain {
    boxes: index::Vec<slot::Var, column::Bounds>,
    scaled: index::Vec<slot::Var, Scaled>,
    // What the strict primal tolerance multiplies the loose one by, per variable.
    strict: index::Vec<slot::Var, f64>,
    // One bit per fixed variable (`scaled.lower == scaled.upper`), kept in lockstep with `scaled`.
    fixed: bitmap::Bitmap,
    fixed_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scaled {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

// The primal tolerance a basic's value is held to, in its scaled units. Loose applies the one
// tolerance to every variable, which the column scales loosen with the box in model units;
// Strict multiplies it by each variable's own factor, which caps that loosening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Allowance {
    Loose(f64),
    Strict(f64),
}

// The rows taken out of the problem without removing them. A deactivated row's logical is boxed
// by the row's activity range over the model's boxes, which every point within those boxes
// meets, so the row constrains nothing; its own box is kept here until it is reactivated, and a
// box change that undo restores lands here instead of on the logical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rows {
    saved: index::Vec<slot::Row, Option<column::Bounds>>,
    structurals: u32,
    deactivated: u32,
}

impl Domain {
    pub(crate) fn new(model: &model::Model, scaling: &scale::Scaling) -> Domain {
        let mut boxes: index::Vec<slot::Var, column::Bounds> = index::Vec::new();
        let mut scaled = index::Vec::new();
        let mut strict = index::Vec::new();
        let total = u32::try_from(
            model
                .boxes()
                .values()
                .len()
                .saturating_add(model.ranges().values().len()),
        )
        .unwrap_or(u32::MAX);
        let mut fixed = bitmap::Bitmap::new(total);
        let mut fixed_count = 0_u32;

        for (var, &bounds) in model.boxes().iter() {
            let factor = scaling.box_factor(var);
            let lower = bounds.lower() as f64 * factor;
            let upper = bounds.upper() as f64 * factor;

            boxes.push(bounds);
            scaled.push(Scaled { lower, upper });
            strict.push(scaling.strict(var));
            if lower == upper && fixed.insert(u32::try_from(var.slot()).unwrap_or(u32::MAX)) {
                fixed_count = fixed_count.saturating_add(1);
            }
        }
        for (row, &range) in model.ranges().iter() {
            let factor = scaling.factor(row).unwrap_or(1.0);
            let lower = range.lower() as f64 * factor;
            let upper = range.upper() as f64 * factor;

            let var = boxes.push(range.bounds());
            scaled.push(Scaled { lower, upper });
            strict.push(
                scaling
                    .logical_of(row)
                    .map_or(1.0, |var| scaling.strict(var)),
            );
            if lower == upper && fixed.insert(u32::try_from(var.slot()).unwrap_or(u32::MAX)) {
                fixed_count = fixed_count.saturating_add(1);
            }
        }

        Domain {
            boxes,
            scaled,
            strict,
            fixed,
            fixed_count,
        }
    }

    pub(crate) fn scaled_slice(&self) -> &[Scaled] {
        self.scaled.values()
    }

    pub(crate) fn fixed_bitmap(&self) -> (&bitmap::Bitmap, u32) {
        (&self.fixed, self.fixed_count)
    }

    pub(crate) fn strict_slice(&self) -> &[f64] {
        self.strict.values()
    }

    pub(crate) fn get(&self, var: slot::Var) -> Result<(f64, f64), engine::InvariantError> {
        self.scaled
            .get(var)
            .map(|scaled| (scaled.lower, scaled.upper))
            .ok_or(engine::InvariantError { at: "domain::get" })
    }

    pub(crate) fn bounds(&self, var: slot::Var) -> Result<column::Bounds, engine::InvariantError> {
        self.boxes.get(var).copied().ok_or(engine::InvariantError {
            at: "domain::bounds",
        })
    }

    // `factor` is the variable's box scale: its row's for a logical, its column's for a structural.
    // The scaled box is computed exactly as `new` computes it, so restoring a box restores its bits.
    pub(crate) fn set(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
        factor: f64,
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError { at: "domain::set" };
        let (low, high) = (bounds.lower(), bounds.upper());

        *self.boxes.get_mut(var).ok_or(missing)? = bounds;
        let scaled = self.scaled.get_mut(var).ok_or(missing)?;
        let was_fixed = scaled.lower == scaled.upper;
        scaled.lower = low as f64 * factor;
        scaled.upper = high as f64 * factor;
        let is_fixed = scaled.lower == scaled.upper;
        if was_fixed != is_fixed {
            let bit = u32::try_from(var.slot()).map_err(|_| missing)?;
            if is_fixed {
                if self.fixed.insert(bit) {
                    self.fixed_count = self.fixed_count.saturating_add(1);
                }
            } else {
                self.fixed.remove(bit);
                self.fixed_count = self.fixed_count.saturating_sub(1);
            }
        }
        Ok(())
    }

    // The box of a new row's logical, after every variable there is; returns that variable.
    pub(crate) fn append(&mut self, bounds: column::Bounds, factor: f64, strict: f64) -> slot::Var {
        let (low, high) = (bounds.lower(), bounds.upper());
        let lower = low as f64 * factor;
        let upper = high as f64 * factor;

        self.strict.push(strict);
        self.scaled.push(Scaled { lower, upper });
        let var = self.boxes.push(bounds);
        let size = u32::try_from(self.boxes.values().len()).unwrap_or(u32::MAX);
        self.fixed.reserve(size);
        if lower == upper
            && self
                .fixed
                .insert(u32::try_from(var.slot()).unwrap_or(u32::MAX))
        {
            self.fixed_count = self.fixed_count.saturating_add(1);
        }
        var
    }

    pub(crate) fn fixed(&self, var: slot::Var) -> Result<bool, engine::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(lower == upper)
    }

    // The value a nonbasic with this status rests at; None for a basic.
    pub(crate) fn rest(
        &self,
        var: slot::Var,
        status: partition::Status,
    ) -> Result<Option<f64>, engine::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(match status {
            partition::Status::Lower => Some(lower),
            partition::Status::Upper => Some(upper),
            partition::Status::Basic(_) => None,
        })
    }

    pub(crate) fn violation_with(bounds: Scaled, value: f64, tolerance: f64) -> f64 {
        if !value.is_finite() {
            f64::NAN
        } else if value > bounds.upper + tolerance {
            value - bounds.upper
        } else if value < bounds.lower - tolerance {
            value - bounds.lower
        } else {
            0.0
        }
    }

    // Signed distance beyond the violated bound, 0 within the tolerance. A value that is not
    // finite is never within its bounds, so it comes back as NaN rather than as feasible.
    pub(crate) fn violation(
        &self,
        var: slot::Var,
        value: f64,
        allowance: Allowance,
    ) -> Result<f64, engine::InvariantError> {
        let &bounds = self
            .scaled
            .get(var)
            .ok_or(engine::InvariantError { at: "domain::get" })?;
        let tolerance = match allowance {
            Allowance::Loose(tolerance) => tolerance,
            Allowance::Strict(tolerance) => {
                tolerance
                    * self
                        .strict
                        .get(var)
                        .copied()
                        .ok_or(engine::InvariantError {
                            at: "domain::violation",
                        })?
            }
        };

        Ok(Domain::violation_with(bounds, value, tolerance))
    }

    // The change in x_j if a nonbasic with this status moved to its other bound.
    pub(crate) fn flip(
        &self,
        var: slot::Var,
        status: partition::Status,
    ) -> Result<f64, engine::InvariantError> {
        let (lower, upper) = self.get(var)?;

        match status {
            partition::Status::Lower => Ok(upper - lower),
            partition::Status::Upper => Ok(lower - upper),
            partition::Status::Basic(_) => Err(engine::InvariantError {
                at: "domain::flip on a basic",
            }),
        }
    }

    // The bound nearer to `value`, the lower one on a tie.
    pub(crate) fn nearer(
        &self,
        var: slot::Var,
        value: f64,
    ) -> Result<partition::Status, engine::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(if (value - lower).abs() <= (upper - value).abs() {
            partition::Status::Lower
        } else {
            partition::Status::Upper
        })
    }

    pub(crate) fn boxes(&self) -> &index::Vec<slot::Var, column::Bounds> {
        &self.boxes
    }
}

impl Rows {
    pub(crate) fn new(structurals: u32, rows: u32) -> Rows {
        let mut saved = index::Vec::new();
        saved.fill(rows, None);

        Rows {
            saved,
            structurals,
            deactivated: 0,
        }
    }

    pub(crate) fn append(&mut self) {
        self.saved.push(None);
    }

    pub(crate) fn any(&self) -> bool {
        self.deactivated != 0
    }

    pub(crate) fn deactivated(&self, row: slot::Row) -> bool {
        self.saved.get(row).is_some_and(Option::is_some)
    }

    // The saved box of a deactivated row's logical; None for any other variable.
    pub(crate) fn saved(&self, var: slot::Var) -> Option<column::Bounds> {
        self.row(var)
            .and_then(|row| self.saved.get(row).copied().flatten())
    }

    // Whether pricing passes over the basic at this position: only a deactivated row's logical.
    pub(crate) fn excludes(
        &self,
        partition: &partition::Partition,
        position: slot::Position,
    ) -> bool {
        self.any()
            && partition
                .basic_at(position)
                .is_ok_and(|var| self.saved(var).is_some())
    }

    // Each row's entry with a deactivated row's set to zero, so no proof leans on that row. With
    // none deactivated, no row is looked up and every value passes through untouched.
    pub(crate) fn zeroed<'r>(
        &'r self,
        values: impl Iterator<Item = f64> + Clone + 'r,
    ) -> impl Iterator<Item = f64> + Clone + 'r {
        let any = self.any();

        (0_u32..).zip(values).map(move |(row, value)| {
            if any && self.deactivated(slot::Row::from_slot(row)) {
                0.0
            } else {
                value
            }
        })
    }

    // The box that frees a row: its activity range over the model's boxes, a side a steering
    // side contributes to saturated at the limit. The row's dual is zeroed while it is
    // deactivated, so no proof reads that box.
    pub(crate) fn activity(
        model: &model::Model,
        row: row::Id,
    ) -> Result<column::Bounds, row::DeactivationError> {
        let unrepresentable = row::DeactivationError::Unrepresentable { row };
        let line = model
            .by_row()
            .line(row.get())
            .ok_or(row::DeactivationError::UnknownRow(row))?;
        let boxes = model.boxes();
        let terms = line
            .map(|(var, value)| {
                boxes
                    .get(var)
                    .map(|&bounds| (value, bounds, model.steering_of(var)))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(engine::InvariantError {
                at: "rows::activity",
            })?;
        let activity = activity::Activity::of(terms);
        if !activity.representable() {
            return Err(unrepresentable);
        }

        activity
            .saturated()
            .map(|clipped| clipped.bounds())
            .ok_or(unrepresentable)
    }

    pub(crate) fn deactivate(
        &mut self,
        row: slot::Row,
        bounds: column::Bounds,
    ) -> Result<(), engine::InvariantError> {
        let saved = self.saved.get_mut(row).ok_or(engine::InvariantError {
            at: "rows::deactivate",
        })?;
        if saved.replace(bounds).is_none() {
            self.deactivated = self.deactivated.saturating_add(1);
        }
        Ok(())
    }

    // The row's own box, which it is active with again; None if it was not deactivated.
    pub(crate) fn reactivate(
        &mut self,
        row: slot::Row,
    ) -> Result<Option<column::Bounds>, engine::InvariantError> {
        let saved = self.saved.get_mut(row).ok_or(engine::InvariantError {
            at: "rows::reactivate",
        })?;
        let bounds = saved.take();
        if bounds.is_some() {
            self.deactivated = self.deactivated.saturating_sub(1);
        }
        Ok(bounds)
    }

    // A deactivated logical's box as an undo restores it, kept until the row is active again.
    pub(crate) fn keep(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError { at: "rows::keep" };
        let row = self.row(var).ok_or(missing)?;
        let saved = self.saved.get_mut(row).ok_or(missing)?;
        if saved.is_none() {
            return Err(missing);
        }

        *saved = Some(bounds);
        Ok(())
    }

    fn row(&self, var: slot::Var) -> Option<slot::Row> {
        u32::try_from(var.slot())
            .ok()?
            .checked_sub(self.structurals)
            .map(slot::Row::from_slot)
    }
}
