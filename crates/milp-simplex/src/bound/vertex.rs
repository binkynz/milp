//! Exact verification of a floating-point optimal basis.
//!
//! A fixed-point 2^-128 grid with rounding both ways instead of rationals, only on scaled or wide LPs.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to linear programming problems. Operations Research Letters 35(6):693-699.

use milp_exact::wide;

use crate::index::Key as _;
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

    #[inline]
    fn fits_interval(
        (lower, upper): (i64, i64),
        sides: BoundSides,
        exponent: i32,
        interval: Interval,
    ) -> Fit {
        if let Some(fit) = Vertex::near_sides(interval, (lower, upper), sides, exponent) {
            return fit;
        }
        if sides == BoundSides::Both {
            return Vertex::far(interval, (lower, upper), exponent);
        }
        Vertex::far_sides(interval, (lower, upper), sides, exponent)
    }

    #[inline]
    fn fits_whole_direct(
        sides: BoundSides,
        lower: i64,
        upper: i64,
        exponent: i32,
        whole: i128,
    ) -> Fit {
        if sides == BoundSides::None {
            return Fit::Within;
        }
        if Vertex::GRID == 128 {
            if (-128..0).contains(&exponent) {
                let low_ok = !matches!(sides, BoundSides::Both | BoundSides::LowerOnly)
                    || whole >= i128::from(lower);
                let high_ok = !matches!(sides, BoundSides::Both | BoundSides::UpperOnly)
                    || whole <= i128::from(upper);
                return if low_ok && high_ok {
                    Fit::Within
                } else {
                    Fit::Outside
                };
            }
            if (0..=125).contains(&exponent)
                && let Ok(shift) = u32::try_from(exponent)
            {
                let tol = 1_i128 << shift;
                let low_ok = !matches!(sides, BoundSides::Both | BoundSides::LowerOnly)
                    || whole >= i128::from(lower) - tol;
                let high_ok = !matches!(sides, BoundSides::Both | BoundSides::UpperOnly)
                    || whole <= i128::from(upper) + tol;
                return if low_ok && high_ok {
                    Fit::Within
                } else {
                    Fit::Outside
                };
            }
        }
        let w = wide::Wide::from_i128_shl128(whole);
        Vertex::fits_interval(
            (lower, upper),
            sides,
            exponent,
            Interval { lower: w, upper: w },
        )
    }

    fn far_sides(
        interval: Interval,
        (lower, upper): (i64, i64),
        sides: BoundSides,
        exponent: i32,
    ) -> Fit {
        let Some(tolerance) = Vertex::point(1, exponent) else {
            return Fit::Outside;
        };
        if matches!(sides, BoundSides::Both | BoundSides::LowerOnly) {
            let Some(floor) =
                Vertex::point(lower, 0).and_then(|bound| bound.checked_sub(tolerance))
            else {
                return Fit::Outside;
            };
            if interval.lower < floor {
                return Fit::Outside;
            }
        }
        if matches!(sides, BoundSides::Both | BoundSides::UpperOnly) {
            let Some(ceiling) =
                Vertex::point(upper, 0).and_then(|bound| bound.checked_add(tolerance))
            else {
                return Fit::Outside;
            };
            if interval.upper > ceiling {
                return Fit::Outside;
            }
        }
        Fit::Within
    }

    // The fit read on whole parts and fractions in i128, where both ends' whole parts fit and
    // the tolerance lies within `[-128, 125]`: the exact same comparison as `far` / `far_sides`,
    // without building the grid endpoints in 384 bits.
    #[inline]
    fn near_sides(
        interval: Interval,
        (lower, upper): (i64, i64),
        sides: BoundSides,
        exponent: i32,
    ) -> Option<Fit> {
        if Vertex::GRID != 128 || sides == BoundSides::None {
            return None;
        }
        let low = interval.lower.split()?;
        let high = interval.upper.split()?;
        Vertex::fits_split_bounds(low, high, (lower, upper), sides, exponent)
    }

    #[inline]
    fn fits_split_bounds(
        low: (i128, u128),
        high: (i128, u128),
        (lower, upper): (i64, i64),
        sides: BoundSides,
        exponent: i32,
    ) -> Option<Fit> {
        if Vertex::GRID != 128 || sides == BoundSides::None {
            return None;
        }
        let check_low = matches!(sides, BoundSides::Both | BoundSides::LowerOnly);
        let check_high = matches!(sides, BoundSides::Both | BoundSides::UpperOnly);
        if (-128..0).contains(&exponent) {
            let shift = u32::try_from(Vertex::GRID.checked_add(exponent)?).ok()?;
            let step = 1_u128.checked_shl(shift)?;
            let low_ok = !check_low || {
                let floor = (i128::from(lower) - 1, 0_u128.wrapping_sub(step));
                low >= floor
            };
            let high_ok = !check_high || {
                let ceiling = (i128::from(upper), step);
                high <= ceiling
            };
            return Some(if low_ok && high_ok {
                Fit::Within
            } else {
                Fit::Outside
            });
        }
        if (0..=125).contains(&exponent) {
            let shift = u32::try_from(exponent).ok()?;
            let tol = 1_i128 << shift;
            let low_ok = !check_low || {
                let floor = (i128::from(lower) - tol, 0_u128);
                low >= floor
            };
            let high_ok = !check_high || {
                let ceiling = (i128::from(upper) + tol, 0_u128);
                high <= ceiling
            };
            return Some(if low_ok && high_ok {
                Fit::Within
            } else {
                Fit::Outside
            });
        }
        None
    }

    #[inline]
    fn fits_split(
        bounds: (i64, i64),
        sides: BoundSides,
        exponent: i32,
        whole: i128,
        frac: u128,
    ) -> Fit {
        if sides == BoundSides::None {
            return Fit::Within;
        }
        let point = (whole, frac);
        if let Some(fit) = Vertex::fits_split_bounds(point, point, bounds, sides, exponent) {
            return fit;
        }
        let w = wide::Wide::from_split(whole, frac);
        if sides == BoundSides::Both {
            return Vertex::far(Interval { lower: w, upper: w }, bounds, exponent);
        }
        Vertex::far_sides(Interval { lower: w, upper: w }, bounds, sides, exponent)
    }

    // The fit with both ends built on the grid.
    fn far(interval: Interval, (lower, upper): (i64, i64), exponent: i32) -> Fit {
        let ends = Vertex::point(1, exponent).and_then(|tolerance| {
            Vertex::point(lower, 0)
                .and_then(|lower| lower.checked_sub(tolerance))
                .zip(Vertex::point(upper, 0).and_then(|upper| upper.checked_add(tolerance)))
        });

        match ends {
            Some((floor, ceiling)) if interval.lower >= floor && interval.upper <= ceiling => {
                Fit::Within
            }
            _ => Fit::Outside,
        }
    }

    // value·2^exponent on the grid.
    fn point(value: i64, exponent: i32) -> Option<wide::Wide> {
        let shift = u32::try_from(Vertex::GRID.checked_add(exponent)?).ok()?;

        wide::Wide::from_i128(i128::from(value)).checked_shl(shift)
    }

    // A finite f64 on the grid, classified as an exact `DyadicPoint` when no bits fall below
    // 2^-GRID or as a rounded `[lower, upper]` grid interval otherwise; None if not finite or out
    // of the 384-bit grid range.
    fn grid_classified(value: f64) -> Option<ClassifiedGrid> {
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        let biased = i32::try_from((bits >> 52) & 0x7ff).ok()?;
        let fraction = bits & ((1 << 52) - 1);
        // Zero, of either sign, is most of a vertex's values: it is on the grid as it stands.
        if biased == 0 && fraction == 0 {
            return Some(ClassifiedGrid::Split {
                point: DyadicPoint {
                    mantissa: 0,
                    shift: 0,
                    negative: false,
                },
                whole: 0,
                frac: 0,
            });
        }
        let (mantissa, exponent) = match biased {
            0 => (fraction, -1074),
            _ => (fraction | (1 << 52), biased - 1075),
        };
        let shift = exponent.checked_add(Vertex::GRID)?;
        let negative = value.is_sign_negative();
        match u32::try_from(shift) {
            Ok(left) if left < 128 => {
                let mag = u128::from(mantissa);
                let f = mag << left;
                let w = if left == 0 {
                    0_u128
                } else {
                    mag >> (128 - left)
                };
                let (whole, frac) = if negative {
                    let (nf, borrow) = 0_u128.overflowing_sub(f);
                    (-(w as i128) - i128::from(borrow), nf)
                } else {
                    (w as i128, f)
                };
                let shift_u16 = u16::try_from(left).ok()?;
                Some(ClassifiedGrid::Split {
                    point: DyadicPoint {
                        mantissa,
                        shift: shift_u16,
                        negative,
                    },
                    whole,
                    frac,
                })
            }
            Ok(left) => {
                let exact = wide::Wide::from_u64_shl_signed(mantissa, left, negative)?;
                let shift_u16 = u16::try_from(left).ok()?;
                Some(ClassifiedGrid::Exact {
                    interval: Interval {
                        lower: exact,
                        upper: exact,
                    },
                    point: DyadicPoint {
                        mantissa,
                        shift: shift_u16,
                        negative,
                    },
                })
            }
            Err(_) => {
                let right = shift.unsigned_abs();
                if right <= mantissa.trailing_zeros() {
                    let shrunk = mantissa >> right;
                    let f = u128::from(shrunk);
                    let (whole, frac) = if negative {
                        let (nf, borrow) = 0_u128.overflowing_sub(f);
                        (-i128::from(borrow), nf)
                    } else {
                        (0_i128, f)
                    };
                    return Some(ClassifiedGrid::Split {
                        point: DyadicPoint {
                            mantissa: shrunk,
                            shift: 0,
                            negative,
                        },
                        whole,
                        frac,
                    });
                }
                let magnitude = wide::Wide::from_i128(i128::from(mantissa));
                let signed = if negative {
                    magnitude.checked_neg()?
                } else {
                    magnitude
                };
                let lower = signed.floor_shr(right);
                let upper = signed.checked_neg()?.floor_shr(right).checked_neg()?;
                Some(ClassifiedGrid::Range(Interval { lower, upper }))
            }
        }
    }

    // A finite f64 on the grid, rounded down and up; None if it is not finite or too large.
    #[cfg(test)]
    fn grid(value: f64) -> Option<Interval> {
        Vertex::grid_classified(value).map(|c| match c {
            ClassifiedGrid::Split { whole, frac, .. } => {
                let wide = wide::Wide::from_split(whole, frac);
                Interval {
                    lower: wide,
                    upper: wide,
                }
            }
            ClassifiedGrid::Exact { interval, .. } => interval,
            ClassifiedGrid::Range(interval) => interval,
        })
    }
}

// Rounded-down and rounded-up value on the exact vertex grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Interval {
    lower: wide::Wide,
    upper: wide::Wide,
}

#[cfg(test)]
mod tests {
    use milp_exact::wide;

    use crate::bound::vertex;
    use crate::model::{builder, fixture};
    use crate::{scale, state};

    // x0 ∈ [0, 2^50] and x1 ∈ [0, 1] in one row x0 + x1 ∈ [lower, upper], checked on the slack
    // basis, where both columns rest at 0 and so does the row's activity.
    fn checked(lower: i64, upper: i64) -> vertex::Fit {
        let mut builder = builder::Builder::new();
        let wide = builder.column(fixture::bounds(0, 1 << 50)).unwrap();
        let unit = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(
                fixture::terms([(wide, 1), (unit, 1)]),
                fixture::between(lower, upper),
            )
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(unit, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let state = state::State::slack(&model, &scaling);

        vertex::Vertex::new()
            .check(&model, &scaling, &state)
            .unwrap()
    }

    #[test]
    fn a_vertex_within_every_box_fits() {
        assert_eq!(checked(0, 1), vertex::Fit::Within);
    }

    // The basic logical's own value is not consulted: the activity comes from the structurals.
    #[test]
    fn a_vertex_a_unit_outside_its_row_does_not_fit() {
        assert_eq!(checked(1, 2), vertex::Fit::Outside);
    }

    #[test]
    fn a_dyadic_value_is_on_the_grid_exactly() {
        let interval = vertex::Vertex::grid(-0.75).unwrap();

        assert_eq!(interval.lower, vertex::Vertex::point(-3, -2).unwrap());
        assert_eq!(interval.upper, interval.lower);
    }

    #[test]
    fn a_value_finer_than_the_grid_is_rounded_down_and_up() {
        let step = vertex::Vertex::point(1, -vertex::Vertex::GRID).unwrap();
        let tiny = scale::Scaling::power(-200);

        let interval = vertex::Vertex::grid(tiny).unwrap();
        assert_eq!((interval.lower, interval.upper), (wide::Wide::ZERO, step));

        let interval = vertex::Vertex::grid(-tiny).unwrap();
        assert_eq!(
            (interval.lower, interval.upper),
            (step.checked_neg().unwrap(), wide::Wide::ZERO)
        );
    }

    #[test]
    fn a_value_that_is_not_finite_has_no_place_on_the_grid() {
        assert!(vertex::Vertex::grid(f64::NAN).is_none());
        assert!(vertex::Vertex::grid(f64::INFINITY).is_none());
    }

    // A value whole·2^128 + fraction on the grid, built from its parts.
    fn joined(whole: i128, fraction: u128) -> wide::Wide {
        let wide = wide::Wide::from_i128;
        let high = wide(whole).checked_shl(128).unwrap();
        let half = wide((fraction >> 1) as i128).checked_shl(1).unwrap();

        high.checked_add(half)
            .unwrap()
            .checked_add(wide((fraction & 1) as i128))
            .unwrap()
    }

    // The fit read on whole parts and fractions agrees with the fit on ends built on the grid, for
    // values at, next to and away from both ends, at every tolerance either reads, and the split of
    // a value gives back its parts.
    #[test]
    fn the_fit_on_whole_parts_agrees_with_the_fit_on_the_grid() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut near, mut within) = (0, 0);
        for _ in 0..20_000 {
            let lower = match next() % 8 {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => (next() % 2_001) as i64 - 1_000,
            };
            let upper = lower.saturating_add((next() % 5) as i64);
            let exponent = (next() % 140) as i32 - 134;
            let shift = 128 + exponent;
            let step = u32::try_from(shift)
                .ok()
                .and_then(|shift| 1_u128.checked_shl(shift))
                .unwrap_or(1);
            let pick = |end: i128, fraction: u128, roll: u64| -> (i128, u128) {
                let (fraction, carry) = match roll % 4 {
                    0 => fraction.overflowing_add(1),
                    1 => {
                        let (value, borrow) = fraction.overflowing_sub(1);
                        (value, borrow)
                    }
                    2 => (fraction, false),
                    _ => (
                        u128::from(roll) << 64 | u128::from(roll.rotate_left(17)),
                        false,
                    ),
                };
                let whole = match (roll % 4, carry) {
                    (0, true) => end + 1,
                    (1, true) => end - 1,
                    _ => end,
                };
                (whole, fraction)
            };
            let (lw, lf) = pick(i128::from(lower) - 1, 0_u128.wrapping_sub(step), next());
            let (hw, hf) = pick(i128::from(upper), step, next());
            let (low, high) = (joined(lw, lf), joined(hw, hf));
            assert_eq!(low.split(), Some((lw, lf)));
            assert_eq!(high.split(), Some((hw, hf)));

            let interval = vertex::Interval {
                lower: low,
                upper: high,
            };
            let far = vertex::Vertex::far(interval, (lower, upper), exponent);
            if let Some(fit) = vertex::Vertex::near_sides(
                interval,
                (lower, upper),
                super::BoundSides::Both,
                exponent,
            ) {
                assert_eq!(fit, far, "{lower} {upper} {exponent} {lw} {lf} {hw} {hf}");
                near += 1;
                within += usize::from(fit == vertex::Fit::Within);
            }
        }
        assert!(near > 10_000 && within > 1_000, "{near} {within}");
    }

    #[test]
    fn zero_of_either_sign_is_on_the_grid_at_zero() {
        let zero = vertex::Interval {
            lower: wide::Wide::ZERO,
            upper: wide::Wide::ZERO,
        };

        assert_eq!(vertex::Vertex::grid(0.0), Some(zero));
        assert_eq!(vertex::Vertex::grid(-0.0), Some(zero));
    }

    // A narrow LP's vertex is checked only when asked for every vertex, as on a solve whose
    // objective exponent was lowered, and then its pass is counted.
    #[test]
    fn a_narrow_vertex_is_checked_when_every_vertex_is() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 4)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(fixture::terms([(x, 1), (y, 1)]), fixture::between(1, 2))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(y, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        assert_eq!(scaling.width(), crate::scale::Width::Narrow);
        // On the slack basis the row's activity is 0, outside [1, 2].
        let state = state::State::slack(&model, &scaling);
        let mut proof = crate::bound::proof::Proof::new(scaling.rows(), scaling.structurals());
        let mut counters = crate::counter::Counters::default();

        let by_width = proof
            .confirm(
                &model,
                &scaling,
                &state,
                &mut counters,
                vertex::Scope::ByWidth,
            )
            .unwrap();
        assert_eq!(
            (by_width, counters.touched.passes.recomputed),
            (vertex::Fit::Within, 0)
        );
        let always = proof
            .confirm(
                &model,
                &scaling,
                &state,
                &mut counters,
                vertex::Scope::Always,
            )
            .unwrap();
        assert_eq!(always, vertex::Fit::Outside);
        assert_eq!(counters.touched.passes.recomputed, model.pass().count());
    }

    #[test]
    fn steering_bounds_on_basic_and_free_interior_nonbasic_pass_vertex_check() {
        let mut b = builder::Builder::new();
        let one_sided = b
            .steered(
                crate::model::column::Bounds::new(0, 1_000_000).unwrap(),
                crate::model::column::Steering::of(
                    crate::model::column::SideRole::Owned,
                    crate::model::column::SideRole::Steering,
                ),
            )
            .unwrap();
        let free = b
            .steered(
                crate::model::column::Bounds::new(-1_000_000, 1_000_000).unwrap(),
                crate::model::column::Steering::of(
                    crate::model::column::SideRole::Steering,
                    crate::model::column::SideRole::Steering,
                ),
            )
            .unwrap();
        b.row(
            fixture::terms([(one_sided, 1), (free, 1)]),
            crate::model::row::Range::Equal(2_000_000),
        )
        .unwrap();
        let (b, _) = b.objective(fixture::terms([(one_sided, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut basis = crate::basis::Basis::new(&scaling, crate::policy::SimplexPolicy::default());
        let mut counters = crate::counter::Counters::default();
        let mut pricing = crate::primal::pricing::Pricing::new(
            state.partition().vars(),
            crate::policy::PrimalPricing::Auto,
        );
        let mut adapter =
            crate::primal::acceptance::PricingAdapter::new(&mut pricing, state.partition().vars());
        basis
            .refactor(
                &mut state,
                &scaling,
                &mut counters,
                &mut adapter,
                None,
                None,
            )
            .unwrap();

        let one_var: crate::slot::Var = one_sided.into();
        let free_var: crate::slot::Var = free.into();
        let pos0 = <crate::slot::Position as crate::index::Key>::from_slot(0);
        basis.ftran_column(&scaling, one_var).unwrap();
        state
            .placement()
            .pivot(
                pos0,
                one_var,
                basis.workspace().column(),
                crate::state::partition::Status::Lower,
            )
            .unwrap();
        state
            .primal_mut()
            .set(one_var, 2_000_000.0 / scaling.column_factor(one_var))
            .unwrap();
        state.primal_mut().set(free_var, 0.0).unwrap();

        assert_eq!(
            vertex::Vertex::new()
                .check(&model, &scaling, &state)
                .unwrap(),
            vertex::Fit::Within
        );

        // Violating the owned lower bound (`< 0`) must still be rejected as `Fit::Outside`.
        state.primal_mut().set(one_var, -1.0).unwrap();
        assert_eq!(
            vertex::Vertex::new()
                .check(&model, &scaling, &state)
                .unwrap(),
            vertex::Fit::Outside
        );
    }

    #[test]
    fn specialized_vertex_check_matches_reference_grid_across_row_widths() {
        for width in [4_usize, 16, 64] {
            let mut b = builder::Builder::new();
            let mut vars = Vec::with_capacity(width);
            let mut terms = Vec::with_capacity(width);
            for i in 0..width {
                let v = b
                    .steered(
                        crate::model::column::Bounds::new(-10_000, 10_000).unwrap(),
                        crate::model::column::Steering::of(
                            crate::model::column::SideRole::Steering,
                            crate::model::column::SideRole::Steering,
                        ),
                    )
                    .unwrap();
                let coeff = if i % 2 == 0 { 3 } else { -2 };
                vars.push((v, coeff));
                terms.push((v, coeff));
            }
            // Compute exact reference row sum for mix of zero, integer, point, and tiny range values.
            let mut vals = Vec::with_capacity(width);
            let tiny = scale::Scaling::power(-150);
            for i in 0..width {
                let val = match i % 4 {
                    0 => 0.0,
                    1 => 7.0,
                    2 => -3.25,
                    _ => tiny,
                };
                vals.push(val);
            }
            let ref_intervals: Vec<_> = vals
                .iter()
                .map(|&v| vertex::Vertex::grid(v).unwrap())
                .collect();
            let mut ref_lo = wide::Wide::ZERO;
            let mut ref_hi = wide::Wide::ZERO;
            for (&(_, coeff), &iv) in vars.iter().zip(ref_intervals.iter()) {
                let c = i128::from(coeff);
                let (from, to) = if c < 0 {
                    (iv.upper, iv.lower)
                } else {
                    (iv.lower, iv.upper)
                };
                ref_lo = ref_lo
                    .checked_add(from.checked_mul_i128(c).unwrap())
                    .unwrap();
                ref_hi = ref_hi.checked_add(to.checked_mul_i128(c).unwrap()).unwrap();
            }
            let (whole_lo, _) = ref_lo.split().unwrap();
            let (whole_hi, frac_hi) = ref_hi.split().unwrap();
            let lo_bound = i64::try_from(whole_lo).unwrap();
            let hi_bound = i64::try_from(whole_hi + i128::from(frac_hi > 0)).unwrap();

            b.row(fixture::terms(terms), fixture::between(lo_bound, hi_bound))
                .unwrap();
            let first = vars.first().expect("v0").0;
            let (b, _) = b.objective(fixture::terms([(first, 1)])).unwrap();
            let model = b.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);
            for (&(var, _), &v) in vars.iter().zip(vals.iter()) {
                let svar: crate::slot::Var = var.into();
                state
                    .primal_mut()
                    .set(svar, v / scaling.column_factor(svar))
                    .unwrap();
            }
            assert_eq!(
                vertex::Vertex::new()
                    .check(&model, &scaling, &state)
                    .unwrap(),
                vertex::Fit::Within,
                "width={width}"
            );

            // Shifting an integer column so the row exceeds hi_bound by 1 unit must fail.
            let second = vars.get(1).expect("v1").0;
            let s1: crate::slot::Var = second.into();
            state
                .primal_mut()
                .set(
                    s1,
                    (vals.get(1).copied().unwrap_or(0.0)
                        - ((lo_bound.abs() + hi_bound.abs() + 100) as f64))
                        / scaling.column_factor(s1),
                )
                .unwrap();
            assert_eq!(
                vertex::Vertex::new()
                    .check(&model, &scaling, &state)
                    .unwrap(),
                vertex::Fit::Outside,
                "width={width}"
            );
        }
    }

    #[test]
    fn near_sides_and_fits_interval_match_far_across_exponents_and_sides() {
        let exponents = [-129, -128, -64, -1, 0, 1, 16, 63, 125, 126];
        let side_cases = [
            super::BoundSides::Both,
            super::BoundSides::LowerOnly,
            super::BoundSides::UpperOnly,
        ];
        let bound_pairs = [(-10_i64, 10_i64), (i64::MIN, i64::MAX), (0, 0)];
        let tiny = scale::Scaling::power(-130);
        let sample_vals = [
            -10.0 - tiny,
            -10.0,
            -10.0 + tiny,
            -1e18,
            0.0,
            10.0 - tiny,
            10.0,
            10.0 + tiny,
            1e18,
        ];
        for &(lower, upper) in &bound_pairs {
            for &exponent in &exponents {
                for &sides in &side_cases {
                    for &val in &sample_vals {
                        let Some(iv) = vertex::Vertex::grid(val) else {
                            continue;
                        };
                        let reference = match sides {
                            super::BoundSides::Both => {
                                vertex::Vertex::far(iv, (lower, upper), exponent)
                            }
                            super::BoundSides::LowerOnly | super::BoundSides::UpperOnly => {
                                vertex::Vertex::far_sides(iv, (lower, upper), sides, exponent)
                            }
                            super::BoundSides::None => vertex::Fit::Within,
                        };
                        if let Some(near) =
                            vertex::Vertex::near_sides(iv, (lower, upper), sides, exponent)
                        {
                            assert_eq!(
                                near, reference,
                                "near_sides mismatch: bounds=({lower},{upper}) exp={exponent} sides={sides:?} val={val}"
                            );
                        }
                        assert_eq!(
                            vertex::Vertex::fits_interval((lower, upper), sides, exponent, iv),
                            reference,
                            "fits_interval mismatch: bounds=({lower},{upper}) exp={exponent} sides={sides:?} val={val}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn activity_handles_mixed_int_point_range_and_overflow_fallback() {
        for width in [6_usize, 18] {
            let mut b = builder::Builder::new();
            let mut terms = Vec::with_capacity(width);
            for i in 0..width {
                let v = b
                    .steered(
                        crate::model::column::Bounds::new(-10_000_000, 10_000_000).unwrap(),
                        crate::model::column::Steering::of(
                            crate::model::column::SideRole::Steering,
                            crate::model::column::SideRole::Steering,
                        ),
                    )
                    .unwrap();
                let coeff = if i % 3 == 0 && i > 0 {
                    if (i / 3) % 2 == 1 {
                        5_000_000_000_i64
                    } else {
                        -5_000_000_000_i64
                    }
                } else if i % 2 == 0 {
                    -3
                } else {
                    7
                };
                terms.push((v, coeff));
            }
            let tiny = scale::Scaling::power(-140);
            let mut vals = Vec::with_capacity(width);
            for i in 0..width {
                let val = match i {
                    0 => 0.0,
                    1 => tiny,
                    2 => -2.25,
                    _ if i % 3 == 0 => 1_000_000.0,
                    _ => 11.0,
                };
                vals.push(val);
            }
            let mut ref_lo = wide::Wide::ZERO;
            let mut ref_hi = wide::Wide::ZERO;
            for (&(_, coeff), &v) in terms.iter().zip(vals.iter()) {
                let iv = vertex::Vertex::grid(v).unwrap();
                let c = i128::from(coeff);
                let (from, to) = if c < 0 {
                    (iv.upper, iv.lower)
                } else {
                    (iv.lower, iv.upper)
                };
                ref_lo = ref_lo
                    .checked_add(from.checked_mul_i128(c).unwrap())
                    .unwrap();
                ref_hi = ref_hi.checked_add(to.checked_mul_i128(c).unwrap()).unwrap();
            }
            let (whole_lo, _) = ref_lo.split().unwrap();
            let (whole_hi, frac_hi) = ref_hi.split().unwrap();
            let lo_bound = i64::try_from(whole_lo).unwrap();
            let hi_bound = i64::try_from(whole_hi + i128::from(frac_hi > 0)).unwrap();

            let row_terms = terms.clone();
            b.row(
                fixture::terms(row_terms),
                fixture::between(lo_bound, hi_bound),
            )
            .unwrap();
            let first = terms.first().expect("t0").0;
            let (b, _) = b.objective(fixture::terms([(first, 1)])).unwrap();
            let model = b.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);
            for (&(var, _), &v) in terms.iter().zip(vals.iter()) {
                let svar: crate::slot::Var = var.into();
                state
                    .primal_mut()
                    .set(svar, v / scaling.column_factor(svar))
                    .unwrap();
            }
            assert_eq!(
                vertex::Vertex::new()
                    .check(&model, &scaling, &state)
                    .unwrap(),
                vertex::Fit::Within
            );
        }

        // Exercise `i128` overflow flushing inside `Vertex::activity` (`ColTag::Int` + fallback).
        let n_large = 5_000_usize;
        let v = vertex::Vertex {
            tags: vec![super::ColTag::Int, super::ColTag::Int, super::ColTag::Point],
            vals: vec![1_i64 << 52, -(1_i64 << 52), 0],
            points: vec![super::DyadicPoint {
                mantissa: (1_u64 << 52) + 1,
                shift: 76,
                negative: false,
            }],
            ranges: Vec::new(),
        };
        let mut vars = Vec::with_capacity(n_large + 1);
        let mut coeffs = Vec::with_capacity(n_large + 1);
        for _ in 0..n_large {
            vars.push(<crate::slot::Var as crate::index::Key>::from_slot(0));
            coeffs.push(1_i64 << 62);
        }
        for _ in 0..n_large {
            vars.push(<crate::slot::Var as crate::index::Key>::from_slot(1));
            coeffs.push(1_i64 << 62);
        }
        vars.push(<crate::slot::Var as crate::index::Key>::from_slot(2));
        coeffs.push(1);
        let act = v.activity((&vars, &coeffs)).unwrap().unwrap();
        let expected_point = wide::Wide::from_u64_shl_signed((1_u64 << 52) + 1, 76, false).unwrap();
        match act {
            super::RowActivity::Interval(iv) => {
                assert_eq!(iv.lower, expected_point);
                assert_eq!(iv.upper, iv.lower);
            }
            super::RowActivity::Split(w, f) => {
                assert_eq!(wide::Wide::from_split(w, f), expected_point);
            }
            super::RowActivity::Whole(_) => panic!("expected Interval or Split due to Point term"),
        }
    }

    #[test]
    fn exact_i64_and_split_accumulation_match_wide_reference() {
        let two_53 = 9_007_199_254_740_992.0_f64;
        assert_eq!(vertex::Vertex::exact_i64(0.0), Some(0));
        assert_eq!(vertex::Vertex::exact_i64(-0.0), Some(0));
        assert_eq!(vertex::Vertex::exact_i64(two_53), Some(1_i64 << 53));
        assert_eq!(vertex::Vertex::exact_i64(-two_53), Some(-(1_i64 << 53)));
        assert_eq!(vertex::Vertex::exact_i64(1.5), None);
        assert_eq!(vertex::Vertex::exact_i64(-1.5), None);
        assert_eq!(vertex::Vertex::exact_i64(f64::NAN), None);
        assert_eq!(vertex::Vertex::exact_i64(f64::INFINITY), None);
        assert_eq!(vertex::Vertex::exact_i64(f64::NEG_INFINITY), None);

        // Borrow/carry across `frac` boundary and mixed `Int` + `Point` returning `Split`.
        let mut v = vertex::Vertex::new();
        v.tags.push(super::ColTag::Int);
        v.vals.push(3);
        for val in [0.75_f64, -1.25_f64, 0.25_f64, scale::Scaling::power(-128)] {
            match vertex::Vertex::grid_classified(val).unwrap() {
                super::ClassifiedGrid::Split { point, .. }
                | super::ClassifiedGrid::Exact { point, .. } => {
                    let idx = i64::try_from(v.points.len()).unwrap();
                    v.points.push(point);
                    v.tags.push(super::ColTag::Point);
                    v.vals.push(idx);
                }
                super::ClassifiedGrid::Range(_) => panic!("expected exact dyadic"),
            }
        }
        let vars: Vec<_> = (0..5_u32)
            .map(<crate::slot::Var as crate::index::Key>::from_slot)
            .collect();
        let coeffs = [2_i64, -3, -2, 5, -7];
        let act = v.activity((&vars, &coeffs)).unwrap().unwrap();
        let super::RowActivity::Split(w, f) = act else {
            panic!("expected Split row activity");
        };
        let mut expected = wide::Wide::from_i128_shl128(6);
        for (&val, &c) in [0.75_f64, -1.25_f64, 0.25_f64, scale::Scaling::power(-128)]
            .iter()
            .zip(&coeffs[1..])
        {
            let term = vertex::Vertex::grid(val)
                .unwrap()
                .lower
                .checked_mul_i128(i128::from(c))
                .unwrap();
            expected = expected.checked_add(term).unwrap();
        }
        assert_eq!(wide::Wide::from_split(w, f), expected);
    }

    #[test]
    fn activity_dyadic_point_matches_wide_reference_across_scales_and_coeffs() {
        let values = [
            -1.25_f64,
            0.375,
            scale::Scaling::power(-128) * 3.0,
            scale::Scaling::power(-130) * -4.0,
            scale::Scaling::power(-140),
            scale::Scaling::power(200) * 1.5,
            scale::Scaling::power(200) * -1.75,
        ];
        let coeffs = [0_i64, 1, -1, 7, -13, i64::MAX, i64::MIN];
        for &a in &values {
            for &b in &values {
                for &ca in &coeffs {
                    for &cb in &coeffs {
                        let mut v = vertex::Vertex::new();
                        let mut expected = Some(super::Interval {
                            lower: wide::Wide::ZERO,
                            upper: wide::Wide::ZERO,
                        });
                        for (val, coeff) in [(a, ca), (b, cb)] {
                            let iv = vertex::Vertex::grid(val).unwrap();
                            let classified = vertex::Vertex::grid_classified(val).unwrap();
                            match classified {
                                super::ClassifiedGrid::Split { point, .. }
                                | super::ClassifiedGrid::Exact { point, .. } => {
                                    let idx = i64::try_from(v.points.len()).unwrap();
                                    v.points.push(point);
                                    v.tags.push(super::ColTag::Point);
                                    v.vals.push(idx);
                                }
                                super::ClassifiedGrid::Range(range_iv) => {
                                    let idx = i64::try_from(v.ranges.len()).unwrap();
                                    v.ranges.push(range_iv);
                                    v.tags.push(super::ColTag::Range);
                                    v.vals.push(idx);
                                }
                            }
                            if coeff != 0 {
                                let c = i128::from(coeff);
                                let (from, to) = if c < 0 {
                                    (iv.upper, iv.lower)
                                } else {
                                    (iv.lower, iv.upper)
                                };
                                expected = expected.and_then(|acc| {
                                    let f = from.checked_mul_i128(c)?;
                                    let t = to.checked_mul_i128(c)?;
                                    Some(super::Interval {
                                        lower: acc.lower.checked_add(f)?,
                                        upper: acc.upper.checked_add(t)?,
                                    })
                                });
                            }
                        }
                        let vars = [
                            <crate::slot::Var as crate::index::Key>::from_slot(0),
                            <crate::slot::Var as crate::index::Key>::from_slot(1),
                        ];
                        let row_coeffs = [ca, cb];
                        let got = v
                            .activity((&vars, &row_coeffs))
                            .unwrap()
                            .map(|act| match act {
                                super::RowActivity::Whole(w) => {
                                    let wide = wide::Wide::from_i128_shl128(w);
                                    super::Interval {
                                        lower: wide,
                                        upper: wide,
                                    }
                                }
                                super::RowActivity::Split(w, f) => {
                                    let wide = wide::Wide::from_split(w, f);
                                    super::Interval {
                                        lower: wide,
                                        upper: wide,
                                    }
                                }
                                super::RowActivity::Interval(iv) => iv,
                            });
                        assert_eq!(got, expected, "a={a} ca={ca} b={b} cb={cb}");
                    }
                }
            }
        }
    }
}
