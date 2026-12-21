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
        let missing = session::InvariantError {
            at: "vertex::check",
        };
        let n_cols = usize::try_from(model.columns()).unwrap_or(0);
        self.tags.clear();
        self.vals.clear();
        self.points.clear();
        self.ranges.clear();
        self.tags.reserve(n_cols);
        self.vals.reserve(n_cols);

        let primal_vals = state.primal().values();
        let domain_boxes = state.domain().boxes_slice();
        let sides = state.partition().side_slice();
        let col_exps = scaling.column_exponents_slice();
        let col_steering = model.column_steering().values();
        let built_boxes = model.boxes().values();
        let row_exps = scaling.row_exponents_slice();
        let row_raw_exps = scaling.row_raw_exponents_slice();
        let row_ranges = model.ranges().values();
        let steered = model.steered();
        let has_free = state.domain().has_free_steered();

        for slot in 0..model.columns() {
            let slot_u = slot as usize;
            let var = slot::Var::from_slot(slot);
            let raw_value = *primal_vals.get(slot_u).ok_or(missing)?;
            let col_exp = col_exps.get(slot_u).copied().unwrap_or(0);
            let value = if raw_value == 0.0 {
                0.0
            } else if col_exp == 0 {
                raw_value
            } else {
                raw_value * scale::Scaling::power(col_exp)
            };
            let bounds = *domain_boxes.get(slot_u).ok_or(missing)?;
            let side = *sides.get(slot_u).ok_or(missing)?;
            let (bound_sides, lower, upper) = if !steered {
                Vertex::bound_window_unsteered(bounds, side)
            } else {
                let st = match (col_steering.get(slot_u), built_boxes.get(slot_u)) {
                    (Some(&s), Some(&built)) => s.in_force(built, bounds),
                    (Some(&s), None) => s,
                    _ => model::column::Steering::NONE,
                };
                let free = has_free && state.domain().is_free_interior(var, raw_value);
                Vertex::bound_window_steered(bounds, side, st, free)
            };
            let primal_exp = policy::VERTEX_EXPONENT + col_exp.min(policy::STRICT_COLUMN_LIMIT);
            if value == 0.0 {
                if bound_sides != BoundSides::None
                    && Vertex::fits_whole_direct(bound_sides, lower, upper, primal_exp, 0)
                        == Fit::Outside
                {
                    return Ok(Fit::Outside);
                }
                self.tags.push(ColTag::Zero);
                self.vals.push(0);
            } else if let Some(iv) = Vertex::exact_i64(value) {
                if bound_sides != BoundSides::None
                    && Vertex::fits_whole_direct(
                        bound_sides,
                        lower,
                        upper,
                        primal_exp,
                        i128::from(iv),
                    ) == Fit::Outside
                {
                    return Ok(Fit::Outside);
                }
                self.tags.push(ColTag::Int);
                self.vals.push(iv);
            } else {
                let Some(classified) = Vertex::grid_classified(value) else {
                    return Ok(Fit::Outside);
                };
                match classified {
                    ClassifiedGrid::Split { point, whole, frac } => {
                        if bound_sides != BoundSides::None
                            && Vertex::fits_split(
                                (lower, upper),
                                bound_sides,
                                primal_exp,
                                whole,
                                frac,
                            ) == Fit::Outside
                        {
                            return Ok(Fit::Outside);
                        }
                        let idx = u32::try_from(self.points.len()).map_err(|_| missing)?;
                        self.points.push(point);
                        self.tags.push(ColTag::Point);
                        self.vals.push(i64::from(idx));
                    }
                    ClassifiedGrid::Exact { interval, point } => {
                        if bound_sides != BoundSides::None
                            && Vertex::fits_interval(
                                (lower, upper),
                                bound_sides,
                                primal_exp,
                                interval,
                            ) == Fit::Outside
                        {
                            return Ok(Fit::Outside);
                        }
                        let idx = u32::try_from(self.points.len()).map_err(|_| missing)?;
                        self.points.push(point);
                        self.tags.push(ColTag::Point);
                        self.vals.push(i64::from(idx));
                    }
                    ClassifiedGrid::Range(grid) => {
                        if bound_sides != BoundSides::None
                            && Vertex::fits_interval((lower, upper), bound_sides, primal_exp, grid)
                                == Fit::Outside
                        {
                            return Ok(Fit::Outside);
                        }
                        let idx = u32::try_from(self.ranges.len()).map_err(|_| missing)?;
                        self.ranges.push(grid);
                        self.tags.push(ColTag::Range);
                        self.vals.push(i64::from(idx));
                    }
                }
            }
        }

        let by_row = model.by_row();
        for slot in 0..model.rows() {
            let line = by_row.line_slices(slot).ok_or(missing)?;
            let Some(activity) = self.activity(line)? else {
                return Ok(Fit::Outside);
            };
            let row_u = slot as usize;
            let logical_u = n_cols.checked_add(row_u).ok_or(missing)?;
            let logical = slot::Var::from_slot(u32::try_from(logical_u).map_err(|_| missing)?);
            let raw_value = *primal_vals.get(logical_u).ok_or(missing)?;
            let bounds = *domain_boxes.get(logical_u).ok_or(missing)?;
            let side = *sides.get(logical_u).ok_or(missing)?;
            let (bound_sides, lower, upper) = if !steered {
                Vertex::bound_window_unsteered(bounds, side)
            } else {
                let st = row_ranges
                    .get(row_u)
                    .map_or(model::column::Steering::NONE, |r| r.steering());
                let free = has_free && state.domain().is_free_interior(logical, raw_value);
                Vertex::bound_window_steered(bounds, side, st, free)
            };
            if bound_sides == BoundSides::None {
                continue;
            }
            let primal_exp = policy::VERTEX_EXPONENT
                + row_exps.get(row_u).copied().unwrap_or(0).min(
                    row_raw_exps
                        .get(row_u)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(policy::STRICT_COLUMN_LIMIT),
                );
            let fit = match activity {
                RowActivity::Whole(whole) => {
                    Vertex::fits_whole_direct(bound_sides, lower, upper, primal_exp, whole)
                }
                RowActivity::Split(whole, frac) => {
                    Vertex::fits_split((lower, upper), bound_sides, primal_exp, whole, frac)
                }
                RowActivity::Interval(interval) => {
                    Vertex::fits_interval((lower, upper), bound_sides, primal_exp, interval)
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
            at: "vertex::activity",
        };
        let mut whole = 0_i128;
        let mut frac = 0_u128;
        let mut has_wide = false;
        let mut point_sum = wide::Wide::ZERO;
        let mut has_range = false;
        let mut low = wide::Wide::ZERO;
        let mut high = wide::Wide::ZERO;

        let limit = self.tags.len().min(self.vals.len());
        let tags = self.tags.get(..limit).ok_or(missing)?;
        let vals = self.vals.get(..limit).ok_or(missing)?;

        for (&var, &coefficient) in vars.iter().zip(coeffs) {
            let slot = var.slot();
            let Some(&tag) = tags.get(slot) else {
                return Err(missing);
            };
            if matches!(tag, ColTag::Zero) || coefficient == 0 {
                continue;
            }
            let raw_val = *vals.get(slot).ok_or(missing)?;
            let coeff = i128::from(coefficient);
            match tag {
                ColTag::Zero => continue,
                ColTag::Int => {
                    let prod = i128::from(raw_val).checked_mul(coeff);
                    if let Some(p) = prod
                        && let Some(next_whole) = whole.checked_add(p)
                    {
                        whole = next_whole;
                        continue;
                    }
                    if whole != 0 || frac != 0 {
                        let flushed = wide::Wide::from_split(whole, frac);
                        let Some(sum) = point_sum.checked_add(flushed) else {
                            return Ok(None);
                        };
                        point_sum = sum;
                        whole = 0;
                        frac = 0;
                    }
                    let term = if let Some(p) = prod {
                        Some(wide::Wide::from_i128_shl128(p))
                    } else {
                        wide::Wide::from_i128_shl128(i128::from(raw_val)).checked_mul_i128(coeff)
                    };
                    let Some(term_w) = term else {
                        return Ok(None);
                    };
                    let Some(next_pt) = point_sum.checked_add(term_w) else {
                        return Ok(None);
                    };
                    point_sum = next_pt;
                    has_wide = true;
                }
                ColTag::Point => {
                    let pt = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.points.get(i))
                        .copied()
                        .ok_or(missing)?;
                    let mag = u128::from(pt.mantissa) * u128::from(coefficient.unsigned_abs());
                    let neg = pt.negative != (coefficient < 0);
                    if pt.shift < 128 {
                        let shift = u32::from(pt.shift);
                        let f_add = mag << shift;
                        let w_add = if shift == 0 {
                            0_u128
                        } else {
                            mag >> (128 - shift)
                        };
                        if neg {
                            let (nf, borrow) = frac.overflowing_sub(f_add);
                            if let Some(w_tot) = w_add
                                .checked_add(u128::from(borrow))
                                .and_then(|w| i128::try_from(w).ok())
                                && let Some(nw) = whole.checked_sub(w_tot)
                            {
                                whole = nw;
                                frac = nf;
                                continue;
                            }
                        } else {
                            let (nf, carry) = frac.overflowing_add(f_add);
                            if let Some(w_tot) = w_add
                                .checked_add(u128::from(carry))
                                .and_then(|w| i128::try_from(w).ok())
                                && let Some(nw) = whole.checked_add(w_tot)
                            {
                                whole = nw;
                                frac = nf;
                                continue;
                            }
                        }
                    }
                    if whole != 0 || frac != 0 {
                        let flushed = wide::Wide::from_split(whole, frac);
                        let Some(sum) = point_sum.checked_add(flushed) else {
                            return Ok(None);
                        };
                        point_sum = sum;
                        whole = 0;
                        frac = 0;
                    }
                    let Some(next_pt) =
                        point_sum.checked_add_u128_shl_signed(mag, u32::from(pt.shift), neg)
                    else {
                        return Ok(None);
                    };
                    point_sum = next_pt;
                    has_wide = true;
                }
                ColTag::Range => {
                    let interval = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.ranges.get(i))
                        .copied()
                        .ok_or(missing)?;
                    let sums = if coefficient == 1 {
                        low.checked_add(interval.lower)
                            .zip(high.checked_add(interval.upper))
                    } else if coefficient == -1 {
                        low.checked_sub(interval.upper)
                            .zip(high.checked_sub(interval.lower))
                    } else {
                        let (from, to) = if coeff < 0 {
                            (interval.upper, interval.lower)
                        } else {
                            (interval.lower, interval.upper)
                        };
                        from.checked_mul_i128(coeff)
                            .zip(to.checked_mul_i128(coeff))
                            .and_then(|(f, t)| low.checked_add(f).zip(high.checked_add(t)))
                    };
                    let Some(sums) = sums else {
                        return Ok(None);
                    };
                    (low, high) = sums;
                    has_range = true;
                }
            }
        }

        if !has_wide && !has_range {
            if frac == 0 {
                return Ok(Some(RowActivity::Whole(whole)));
            }
            return Ok(Some(RowActivity::Split(whole, frac)));
        }

        let mut total_lo = if whole != 0 || frac != 0 {
            wide::Wide::from_split(whole, frac)
        } else {
            wide::Wide::ZERO
        };
        if has_wide {
            let Some(sum) = total_lo.checked_add(point_sum) else {
                return Ok(None);
            };
            total_lo = sum;
        }
        let mut total_hi = total_lo;
        if has_range {
            let Some(l) = total_lo.checked_add(low) else {
                return Ok(None);
            };
            let Some(h) = total_hi.checked_add(high) else {
                return Ok(None);
            };
            total_lo = l;
            total_hi = h;
        }
        Ok(Some(RowActivity::Interval(Interval {
            lower: total_lo,
            upper: total_hi,
        })))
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
