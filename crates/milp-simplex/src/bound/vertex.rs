//! Exact verification of a floating-point optimal basis.
//!
//! A fixed-point 2^-128 grid with rounding both ways instead of rationals, only on scaled or wide LPs.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to linear programming problems. Operations Research Letters 35(6):693-699.

use milp_exact::wide;

use crate::index::Key as _;
use crate::state::{self, partition};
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
    Interval(Interval),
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
    points: Vec<wide::Wide>,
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
        if value.is_finite() && value.abs() <= 9_007_199_254_740_992.0 && value.fract() == 0.0 {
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

        for slot in 0..model.columns() {
            let var = slot::Var::from_slot(slot);
            let raw_value = state.primal().value(var)?;
            let value = raw_value * scaling.column_factor(var);
            if value == 0.0 {
                if Vertex::fits_whole(model, scaling, state, var, raw_value, 0)? == Fit::Outside {
                    return Ok(Fit::Outside);
                }
                self.tags.push(ColTag::Zero);
                self.vals.push(0);
            } else if let Some(iv) = Vertex::exact_i64(value) {
                if Vertex::fits_whole(model, scaling, state, var, raw_value, i128::from(iv))?
                    == Fit::Outside
                {
                    return Ok(Fit::Outside);
                }
                self.tags.push(ColTag::Int);
                self.vals.push(iv);
            } else {
                let Some(grid) = Vertex::grid(value) else {
                    return Ok(Fit::Outside);
                };
                if Vertex::fits(model, scaling, state, var, raw_value, grid)? == Fit::Outside {
                    return Ok(Fit::Outside);
                }
                if grid.lower == grid.upper {
                    let idx = u32::try_from(self.points.len()).map_err(|_| missing)?;
                    self.points.push(grid.lower);
                    self.tags.push(ColTag::Point);
                    self.vals.push(i64::from(idx));
                } else {
                    let idx = u32::try_from(self.ranges.len()).map_err(|_| missing)?;
                    self.ranges.push(grid);
                    self.tags.push(ColTag::Range);
                    self.vals.push(i64::from(idx));
                }
            }
        }

        for slot in 0..model.rows() {
            let line = model.by_row().line(slot).ok_or(missing)?;
            let Some(activity) = self.activity(line)? else {
                return Ok(Fit::Outside);
            };
            let logical = scaling
                .logical_of(slot::Row::from_slot(slot))
                .ok_or(missing)?;
            let raw_value = state.primal().value(logical)?;
            let fit = match activity {
                RowActivity::Whole(whole) => {
                    Vertex::fits_whole(model, scaling, state, logical, raw_value, whole)?
                }
                RowActivity::Interval(interval) => {
                    Vertex::fits(model, scaling, state, logical, raw_value, interval)?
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
        line: impl Iterator<Item = (slot::Var, i64)>,
    ) -> Result<Option<RowActivity>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "vertex::activity",
        };
        let mut int_sum = 0_i128;
        let mut has_point = false;
        let mut point_sum = wide::Wide::ZERO;
        let mut has_range = false;
        let mut low = wide::Wide::ZERO;
        let mut high = wide::Wide::ZERO;

        for (var, coefficient) in line {
            let slot = var.slot();
            let Some(&tag) = self.tags.get(slot) else {
                return Err(missing);
            };
            if matches!(tag, ColTag::Zero) || coefficient == 0 {
                continue;
            }
            let raw_val = self.vals.get(slot).copied().ok_or(missing)?;
            let coeff = i128::from(coefficient);
            match tag {
                ColTag::Zero => continue,
                ColTag::Int => {
                    let prod = i128::from(raw_val).checked_mul(coeff);
                    if !has_point
                        && !has_range
                        && let Some(p) = prod
                        && let Some(next_sum) = int_sum.checked_add(p)
                    {
                        int_sum = next_sum;
                        continue;
                    }
                    if int_sum != 0 {
                        let Some(flushed) = wide::Wide::from_i128(int_sum).checked_shl(128) else {
                            return Ok(None);
                        };
                        let Some(sum) = point_sum.checked_add(flushed) else {
                            return Ok(None);
                        };
                        point_sum = sum;
                        int_sum = 0;
                    }
                    let term = if let Some(p) = prod {
                        wide::Wide::from_i128(p).checked_shl(128)
                    } else {
                        wide::Wide::from_i128(i128::from(raw_val))
                            .checked_shl(128)
                            .and_then(|w| w.checked_mul_i128(coeff))
                    };
                    let Some(term_w) = term else {
                        return Ok(None);
                    };
                    let Some(next_pt) = point_sum.checked_add(term_w) else {
                        return Ok(None);
                    };
                    point_sum = next_pt;
                    has_point = true;
                }
                ColTag::Point => {
                    let pt = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.points.get(i))
                        .copied()
                        .ok_or(missing)?;
                    let Some(term_w) = pt.checked_mul_i128(coeff) else {
                        return Ok(None);
                    };
                    let Some(next_pt) = point_sum.checked_add(term_w) else {
                        return Ok(None);
                    };
                    point_sum = next_pt;
                    has_point = true;
                }
                ColTag::Range => {
                    let interval = usize::try_from(raw_val)
                        .ok()
                        .and_then(|i| self.ranges.get(i))
                        .copied()
                        .ok_or(missing)?;
                    let (from, to) = if coeff < 0 {
                        (interval.upper, interval.lower)
                    } else {
                        (interval.lower, interval.upper)
                    };
                    let Some(sums) = from
                        .checked_mul_i128(coeff)
                        .zip(to.checked_mul_i128(coeff))
                        .and_then(|(f, t)| low.checked_add(f).zip(high.checked_add(t)))
                    else {
                        return Ok(None);
                    };
                    (low, high) = sums;
                    has_range = true;
                }
            }
        }

        if !has_point && !has_range {
            return Ok(Some(RowActivity::Whole(int_sum)));
        }

        let mut total_lo = wide::Wide::ZERO;
        if int_sum != 0 {
            let Some(flushed) = wide::Wide::from_i128(int_sum).checked_shl(128) else {
                return Ok(None);
            };
            total_lo = flushed;
        }
        if has_point {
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

    fn bound_window(
        model: &model::Model,
        state: &state::State,
        var: slot::Var,
        raw_value: f64,
    ) -> Result<(BoundSides, i64, i64), session::InvariantError> {
        let bounds = state.domain().bounds(var)?;
        let status = state.partition().status(var)?;
        let steering = match model.bounds(var) {
            Some(built) => model.steering_of(var).in_force(built, bounds),
            None => model.steering_of(var),
        };
        let free_interior = state.domain().is_free_interior(var, raw_value);
        Ok(match status {
            partition::Status::Basic(_) => {
                (BoundSides::owned(steering), bounds.lower(), bounds.upper())
            }
            partition::Status::Lower => (
                if free_interior && steering.lower.is_steering() && steering.upper.is_steering() {
                    BoundSides::None
                } else {
                    BoundSides::Both
                },
                bounds.lower(),
                bounds.lower(),
            ),
            partition::Status::Upper => (
                if free_interior && steering.lower.is_steering() && steering.upper.is_steering() {
                    BoundSides::None
                } else {
                    BoundSides::Both
                },
                bounds.upper(),
                bounds.upper(),
            ),
        })
    }

    fn fits_interval(
        (lower, upper): (i64, i64),
        sides: BoundSides,
        exponent: i32,
        interval: Interval,
    ) -> Fit {
        if sides == BoundSides::Both {
            if let Some(fit) = Vertex::near(interval, (lower, upper), exponent) {
                return fit;
            }
            return Vertex::far(interval, (lower, upper), exponent);
        }
        Vertex::far_sides(interval, (lower, upper), sides, exponent)
    }

    fn fits_whole(
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        var: slot::Var,
        raw_value: f64,
        whole: i128,
    ) -> Result<Fit, session::InvariantError> {
        let (sides, lower, upper) = Vertex::bound_window(model, state, var, raw_value)?;
        if sides == BoundSides::None {
            return Ok(Fit::Within);
        }
        let exponent = policy::VERTEX_EXPONENT + scaling.primal_exponent(var);
        if Vertex::GRID == 128 && (-128..0).contains(&exponent) {
            let low_ok = !matches!(sides, BoundSides::Both | BoundSides::LowerOnly)
                || whole >= i128::from(lower);
            let high_ok = !matches!(sides, BoundSides::Both | BoundSides::UpperOnly)
                || whole <= i128::from(upper);
            return Ok(if low_ok && high_ok {
                Fit::Within
            } else {
                Fit::Outside
            });
        }
        let Some(w) = wide::Wide::from_i128(whole).checked_shl(128) else {
            return Ok(Fit::Outside);
        };
        Ok(Vertex::fits_interval(
            (lower, upper),
            sides,
            exponent,
            Interval { lower: w, upper: w },
        ))
    }

    // Both ends of a value within the variable's owned box, or within the tolerance of the
    // bound a nonbasic rests at, which lies in its box. Basic variables with an active
    // `SideRole::Steering` stand-in (and doubly-steered free nonbasics held at interior zero)
    // have no true model bound on that side.
    fn fits(
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        var: slot::Var,
        raw_value: f64,
        interval: Interval,
    ) -> Result<Fit, session::InvariantError> {
        let (sides, lower, upper) = Vertex::bound_window(model, state, var, raw_value)?;
        if sides == BoundSides::None {
            return Ok(Fit::Within);
        }
        let exponent = policy::VERTEX_EXPONENT + scaling.primal_exponent(var);
        Ok(Vertex::fits_interval(
            (lower, upper),
            sides,
            exponent,
            interval,
        ))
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

    // The fit read on whole parts and fractions in i128, where the tolerance is finer than a unit
    // and both ends' whole parts fit, as it is on nearly every variable: the same comparison as
    // `far`'s, without building the ends on the grid. On the 2^-128 grid the ends are
    // (lower − 1)·2^128 + (2^128 − 2^shift) and upper·2^128 + 2^shift, and a value split into its
    // whole part and fraction compares with them as the pair does, in order.
    fn near(interval: Interval, (lower, upper): (i64, i64), exponent: i32) -> Option<Fit> {
        if Vertex::GRID != 128 {
            return None;
        }
        let shift = u32::try_from(Vertex::GRID.checked_add(exponent)?).ok()?;
        let step = 1_u128.checked_shl(shift)?;
        let (low, high) = (interval.lower.split()?, interval.upper.split()?);

        let floor = (i128::from(lower) - 1, 0_u128.wrapping_sub(step));
        let ceiling = (i128::from(upper), step);
        Some(match low >= floor && high <= ceiling {
            true => Fit::Within,
            false => Fit::Outside,
        })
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

    // A finite f64 on the grid, rounded down and up; None if it is not finite or too large.
    fn grid(value: f64) -> Option<Interval> {
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        let biased = i32::try_from((bits >> 52) & 0x7ff).ok()?;
        let fraction = bits & ((1 << 52) - 1);
        // Zero, of either sign, is most of a vertex's values: it is on the grid as it stands.
        if biased == 0 && fraction == 0 {
            return Some(Interval {
                lower: wide::Wide::ZERO,
                upper: wide::Wide::ZERO,
            });
        }
        let (mantissa, exponent) = match biased {
            0 => (fraction, -1074),
            _ => (fraction | (1 << 52), biased - 1075),
        };
        let magnitude = wide::Wide::from_i128(i128::from(mantissa));
        let signed = if value.is_sign_negative() {
            magnitude.checked_neg()?
        } else {
            magnitude
        };

        let shift = exponent.checked_add(Vertex::GRID)?;
        match u32::try_from(shift) {
            Ok(left) => signed.checked_shl(left).map(|exact| Interval {
                lower: exact,
                upper: exact,
            }),
            Err(_) => {
                let right = shift.unsigned_abs();
                let lower = signed.floor_shr(right);
                let upper = signed.checked_neg()?.floor_shr(right).checked_neg()?;
                Some(Interval { lower, upper })
            }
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
            if let Some(fit) = vertex::Vertex::near(interval, (lower, upper), exponent) {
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
}
