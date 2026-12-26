//! Exact verification of a floating-point optimal basis.
//!
//! A fixed-point 2^-128 grid with rounding both ways instead of rationals, only on scaled or wide LPs.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to linear programming problems. Operations Research Letters 35(6):693-699.

mod grid;

use milp_core::index::Key as _;
use milp_exact::wide;

use crate::state;
use crate::{model, scale, slot};
use crate::{policy, session};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColTag {
    Zero,
    Int,
    Point,
    Range,
}

enum RowActivity {
    Whole(i128),
    Split(i128, u128),
    Interval(Interval),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DyadicPoint {
    mantissa: u64,
    shift: u16,
    negative: bool,
}

enum ClassifiedGrid {
    Split {
        point: DyadicPoint,
        whole: i128,
        frac: u128,
    },
    Exact {
        interval: Interval,
        point: DyadicPoint,
    },
    Range(Interval),
}

// The exact check of an optimum's vertex. Every structural's value x_j = x̃_j·2^k_j is a dyadic
// f64, so it and every row's activity Σ a_ij·x_j are evaluated exactly on a grid of 2^-GRID,
// each value rounded down and up, and both ends are held to the box in force, or for a nonbasic
// to the bound it rests at. The tolerance is 2^VERTEX_EXPONENT at the variable's scale with the
// column scales' share capped, in model units: below what the f64 iterate can miss by on a
// sound basis, and below what the loose primal tolerance allows a variable once its column
// scales pass that cap, about 2^-7 units at the wide LP's 2^16 and hundreds of units at 2^32.
#[derive(Debug)]
pub(crate) struct Vertex {
    tags: Vec<ColTag>,
    vals: Vec<i64>,
    points: Vec<DyadicPoint>,
    ranges: Vec<Interval>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundSides {
    None,
    LowerOnly,
    UpperOnly,
    Both,
}

impl BoundSides {
    fn owned(steering: model::column::Steering) -> BoundSides {
        match (!steering.lower.is_steering(), !steering.upper.is_steering()) {
            (true, true) => BoundSides::Both,
            (true, false) => BoundSides::LowerOnly,
            (false, true) => BoundSides::UpperOnly,
            (false, false) => BoundSides::None,
        }
    }
}

// Whether a vertex lies within every box in force, to the vertex check's tolerance, as exact
// arithmetic finds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fit {
    Within,
    Outside,
}

// Which optima the exact vertex check holds: those of an LP whose column scales pass the narrow
// limit, by its width, or every one, as on a solve whose objective exponent was lowered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Scope {
    #[default]
    ByWidth,
    Always,
}

const CHECK: &&str = &"vertex::check";

// The sides a value is held to, with the lower and upper end.
type Window = (BoundSides, i64, i64);

// The boxes in force over the iterate's values, by variable.
struct Boxes<'a> {
    state: &'a state::State,
    primal: &'a [f64],
    bounds: &'a [model::column::Bounds],
    sides: &'a [i8],
    steered: bool,
    has_free: bool,
}

impl Boxes<'_> {
    #[inline]
    fn window(
        &self,
        var: slot::Var,
        raw_value: f64,
        steering: impl FnOnce(model::column::Bounds) -> model::column::Steering,
    ) -> Result<Window, session::InvariantError> {
        let missing = session::InvariantError { at: CHECK };
        let bounds = *self.bounds.get(var.slot()).ok_or(missing)?;
        let side = *self.sides.get(var.slot()).ok_or(missing)?;
        if !self.steered {
            return Ok(Vertex::bound_window_unsteered(bounds, side));
        }
        let free = self.has_free && self.state.domain().is_free_interior(var, raw_value);
        Ok(Vertex::bound_window_steered(
            bounds,
            side,
            steering(bounds),
            free,
        ))
    }
}

// A row's activity while it is summed: in machine integers as far as they fit, with the terms
// past them and the rounded ones apart. Every method gives none where the wide range is left.
struct RowSum {
    whole: i128,
    frac: u128,
    wide: wide::Wide,
    has_wide: bool,
    low: wide::Wide,
    high: wide::Wide,
    has_range: bool,
}

impl RowSum {
    const ZERO: RowSum = RowSum {
        whole: 0,
        frac: 0,
        wide: wide::Wide::ZERO,
        has_wide: false,
        low: wide::Wide::ZERO,
        high: wide::Wide::ZERO,
        has_range: false,
    };

    // Moves the machine integers' part into the wide sum, which the next term joins.
    fn widen(&mut self) -> Option<()> {
        if self.whole != 0 || self.frac != 0 {
            let flushed = wide::Wide::from_split(self.whole, self.frac);
            self.wide = self.wide.checked_add(flushed)?;
            self.whole = 0;
            self.frac = 0;
        }
        self.has_wide = true;
        Some(())
    }

    #[inline]
    fn add_whole(&mut self, value: i64, coefficient: i64) -> Option<()> {
        // The product of two 64-bit integers always fits.
        let product = i128::from(value) * i128::from(coefficient);
        if let Some(whole) = self.whole.checked_add(product) {
            self.whole = whole;
            return Some(());
        }
        self.widen()?;
        self.wide = self
            .wide
            .checked_add(wide::Wide::from_i128_shl128(product))?;
        Some(())
    }

    #[inline]
    fn add_point(&mut self, point: DyadicPoint, coefficient: i64) -> Option<()> {
        let magnitude = u128::from(point.mantissa) * u128::from(coefficient.unsigned_abs());
        let negative = point.negative != (coefficient < 0);
        let shift = u32::from(point.shift);
        if shift < 128 {
            let below = magnitude << shift;
            let above = match shift {
                0 => 0,
                _ => magnitude >> (128 - shift),
            };
            let (frac, carry) = if negative {
                self.frac.overflowing_sub(below)
            } else {
                self.frac.overflowing_add(below)
            };
            let whole = above
                .checked_add(u128::from(carry))
                .and_then(|above| i128::try_from(above).ok())
                .and_then(|above| match negative {
                    true => self.whole.checked_sub(above),
                    false => self.whole.checked_add(above),
                });
            if let Some(whole) = whole {
                self.whole = whole;
                self.frac = frac;
                return Some(());
            }
        }
        self.widen()?;
        self.wide = self
            .wide
            .checked_add_u128_shl_signed(magnitude, shift, negative)?;
        Some(())
    }

    fn add_range(&mut self, interval: &Interval, coefficient: i64) -> Option<()> {
        (self.low, self.high) = match coefficient {
            1 => (
                self.low.checked_add(interval.lower)?,
                self.high.checked_add(interval.upper)?,
            ),
            -1 => (
                self.low.checked_sub(interval.upper)?,
                self.high.checked_sub(interval.lower)?,
            ),
            _ => {
                let (from, to) = if coefficient < 0 {
                    (interval.upper, interval.lower)
                } else {
                    (interval.lower, interval.upper)
                };
                let by = i128::from(coefficient);
                (
                    self.low.checked_add(from.checked_mul_i128(by)?)?,
                    self.high.checked_add(to.checked_mul_i128(by)?)?,
                )
            }
        };
        self.has_range = true;
        Some(())
    }

    fn finish(self) -> Option<RowActivity> {
        if !self.has_wide && !self.has_range {
            return Some(match self.frac {
                0 => RowActivity::Whole(self.whole),
                frac => RowActivity::Split(self.whole, frac),
            });
        }
        let mut lower = wide::Wide::from_split(self.whole, self.frac);
        if self.has_wide {
            lower = lower.checked_add(self.wide)?;
        }
        let mut upper = lower;
        if self.has_range {
            lower = lower.checked_add(self.low)?;
            upper = upper.checked_add(self.high)?;
        }
        Some(RowActivity::Interval(Interval { lower, upper }))
    }
}

impl Vertex {
    const GRID: i32 = 128;

    pub(crate) fn new() -> Vertex {
        Vertex {
            tags: Vec::new(),
            vals: Vec::new(),
            points: Vec::new(),
            ranges: Vec::new(),
        }
    }

    #[inline]
    fn exact_i64(value: f64) -> Option<i64> {
        if value.abs() <= 9_007_199_254_740_992.0 {
            let iv = value as i64;
            if (iv as f64) == value {
                return Some(iv);
            }
        }
        None
    }

    pub(crate) fn check(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Fit, session::InvariantError> {
        let boxes = Boxes {
            state,
            primal: state.primal().values(),
            bounds: state.domain().boxes_slice(),
            sides: state.partition().side_slice(),
            steered: model.steered(),
            has_free: state.domain().has_free_steered(),
        };
        match self.check_columns(model, scaling, &boxes)? {
            Fit::Within => self.check_rows(model, scaling, &boxes),
            Fit::Outside => Ok(Fit::Outside),
        }
    }

    fn check_columns(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        boxes: &Boxes<'_>,
    ) -> Result<Fit, session::InvariantError> {
        let missing = session::InvariantError { at: CHECK };
        let n_cols = usize::try_from(model.columns()).unwrap_or(0);
        self.tags.clear();
        self.vals.clear();
        self.points.clear();
        self.ranges.clear();
        self.tags.reserve(n_cols);
        self.vals.reserve(n_cols);

        let col_exps = scaling.column_exponents_slice();
        let col_steering = model.column_steering().values();
        let built_boxes = model.boxes().values();
        for slot in 0..model.columns() {
            let slot_u = slot as usize;
            let raw_value = *boxes.primal.get(slot_u).ok_or(missing)?;
            let col_exp = *col_exps.get(slot_u).ok_or(missing)?;
            let value = if raw_value == 0.0 {
                0.0
            } else if col_exp == 0 {
                raw_value
            } else {
                raw_value * scale::Scaling::power(col_exp)
            };
            let window = boxes.window(slot::Var::from_slot(slot), raw_value, |bounds| {
                match (col_steering.get(slot_u), built_boxes.get(slot_u)) {
                    (Some(&s), Some(&built)) => s.in_force(built, bounds),
                    (Some(&s), None) => s,
                    _ => model::column::Steering::NONE,
                }
            })?;
            let primal_exp = policy::VERTEX_EXPONENT + col_exp.min(policy::STRICT_COLUMN_LIMIT);
            if self.admit(value, window, primal_exp)? == Fit::Outside {
                return Ok(Fit::Outside);
            }
        }
        Ok(Fit::Within)
    }

    // Keeps a structural's value on the grid, for the rows' activities, if it lies in its window.
    #[inline]
    fn admit(
        &mut self,
        value: f64,
        (sides, lower, upper): Window,
        exponent: i32,
    ) -> Result<Fit, session::InvariantError> {
        let missing = session::InvariantError { at: CHECK };
        let bounded = sides != BoundSides::None;
        let whole = if value == 0.0 {
            Some(0)
        } else {
            Vertex::exact_i64(value)
        };
        if let Some(whole) = whole {
            if Vertex::fits_whole_direct(sides, lower, upper, exponent, i128::from(whole))
                == Fit::Outside
            {
                return Ok(Fit::Outside);
            }
            self.tags.push(match whole {
                0 => ColTag::Zero,
                _ => ColTag::Int,
            });
            self.vals.push(whole);
            return Ok(Fit::Within);
        }
        let Some(classified) = Vertex::grid_classified(value) else {
            return Ok(Fit::Outside);
        };
        let window = (lower, upper);
        let outside = bounded
            && Fit::Outside
                == match &classified {
                    ClassifiedGrid::Split { whole, frac, .. } => {
                        Vertex::fits_split(window, sides, exponent, *whole, *frac)
                    }
                    ClassifiedGrid::Exact { interval, .. } | ClassifiedGrid::Range(interval) => {
                        Vertex::fits_interval(window, sides, exponent, *interval)
                    }
                };
        if outside {
            return Ok(Fit::Outside);
        }
        let (tag, at) = match classified {
            ClassifiedGrid::Split { point, .. } | ClassifiedGrid::Exact { point, .. } => {
                self.points.push(point);
                (ColTag::Point, self.points.len() - 1)
            }
            ClassifiedGrid::Range(interval) => {
                self.ranges.push(interval);
                (ColTag::Range, self.ranges.len() - 1)
            }
        };
        let at = u32::try_from(at).map_err(|_| missing)?;
        self.tags.push(tag);
        self.vals.push(i64::from(at));
        Ok(Fit::Within)
    }

    fn check_rows(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        boxes: &Boxes<'_>,
    ) -> Result<Fit, session::InvariantError> {
        let missing = session::InvariantError { at: CHECK };
        let row_exps = scaling.row_exponents_slice();
        let row_raw_exps = scaling.row_raw_exponents_slice();
        let row_ranges = model.ranges().values();
        let by_row = model.by_row();
        for slot in 0..model.rows() {
            let line = by_row.line_slices(slot).ok_or(missing)?;
            let Some(activity) = self.activity(line)? else {
                return Ok(Fit::Outside);
            };
            let row = slot as usize;
            let logical = model.columns().checked_add(slot).ok_or(missing)?;
            let raw_value = *boxes.primal.get(logical as usize).ok_or(missing)?;
            let (sides, lower, upper) =
                boxes.window(slot::Var::from_slot(logical), raw_value, |_| {
                    row_ranges
                        .get(row)
                        .map_or(model::column::Steering::NONE, |r| r.steering())
                })?;
            if sides == BoundSides::None {
                continue;
            }
            let row_exp = *row_exps.get(row).ok_or(missing)?;
            let raw_exp = *row_raw_exps.get(row).ok_or(missing)?;
            let primal_exp = policy::VERTEX_EXPONENT
                + row_exp.min(raw_exp.saturating_add(policy::STRICT_COLUMN_LIMIT));
            let fit = match activity {
                RowActivity::Whole(whole) => {
                    Vertex::fits_whole_direct(sides, lower, upper, primal_exp, whole)
                }
                RowActivity::Split(whole, frac) => {
                    Vertex::fits_split((lower, upper), sides, primal_exp, whole, frac)
                }
                RowActivity::Interval(interval) => {
                    Vertex::fits_interval((lower, upper), sides, primal_exp, interval)
                }
            };
            if fit == Fit::Outside {
                return Ok(Fit::Outside);
            }
        }
        Ok(Fit::Within)
    }

    // Σ a_ij·x_j rounded down and up; None if it leaves the wide range.
    fn activity(
        &self,
        (vars, coeffs): (&[slot::Var], &[i64]),
    ) -> Result<Option<RowActivity>, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"vertex::activity",
        };
        let limit = self.tags.len().min(self.vals.len());
        let tags = self.tags.get(..limit).ok_or(missing)?;
        let vals = self.vals.get(..limit).ok_or(missing)?;

        let mut sum = RowSum::ZERO;
        for (&var, &coefficient) in vars.iter().zip(coeffs) {
            let slot = var.slot();
            let tag = *tags.get(slot).ok_or(missing)?;
            if matches!(tag, ColTag::Zero) || coefficient == 0 {
                continue;
            }
            let raw_val = *vals.get(slot).ok_or(missing)?;
            let added = match tag {
                ColTag::Zero => continue,
                ColTag::Int => sum.add_whole(raw_val, coefficient),
                ColTag::Point => {
                    let point = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.points.get(i))
                        .ok_or(missing)?;
                    sum.add_point(*point, coefficient)
                }
                ColTag::Range => {
                    let interval = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.ranges.get(i))
                        .ok_or(missing)?;
                    sum.add_range(interval, coefficient)
                }
            };
            if added.is_none() {
                return Ok(None);
            }
        }
        Ok(sum.finish())
    }

    #[inline]
    fn bound_window_unsteered(bounds: model::column::Bounds, side: i8) -> (BoundSides, i64, i64) {
        if side == 0 {
            (BoundSides::Both, bounds.lower(), bounds.upper())
        } else if side > 0 {
            (BoundSides::Both, bounds.lower(), bounds.lower())
        } else {
            (BoundSides::Both, bounds.upper(), bounds.upper())
        }
    }

    #[inline]
    fn bound_window_steered(
        bounds: model::column::Bounds,
        side: i8,
        steering: model::column::Steering,
        free_interior: bool,
    ) -> (BoundSides, i64, i64) {
        if side == 0 {
            (BoundSides::owned(steering), bounds.lower(), bounds.upper())
        } else {
            let sides =
                if free_interior && steering.lower.is_steering() && steering.upper.is_steering() {
                    BoundSides::None
                } else {
                    BoundSides::Both
                };
            let rest = if side > 0 {
                bounds.lower()
            } else {
                bounds.upper()
            };
            (sides, rest, rest)
        }
    }
}

// Rounded-down and rounded-up value on the exact vertex grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Interval {
    lower: wide::Wide,
    upper: wide::Wide,
}

#[cfg(test)]
mod tests;
