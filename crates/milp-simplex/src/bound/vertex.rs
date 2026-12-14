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

// The exact check of an optimum's vertex. Every structural's value x_j = x̃_j·2^k_j is a dyadic
// f64, so it and every row's activity Σ a_ij·x_j are evaluated exactly on a grid of 2^-GRID,
// each value rounded down and up, and both ends are held to the box in force, or for a nonbasic
// to the bound it rests at. The tolerance is 2^VERTEX_EXPONENT at the variable's scale with the
// column scales' share capped, in model units: below what the f64 iterate can miss by on a
// sound basis, and below what the loose primal tolerance allows a variable once its column
// scales pass that cap, about 2^-7 units at the wide LP's 2^16 and hundreds of units at 2^32.
#[derive(Debug)]
pub(crate) struct Vertex {
    // Each structural's value on the grid, rounded down and up.
    columns: Vec<Interval>,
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
            columns: Vec::new(),
        }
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

        self.columns.clear();
        self.columns
            .reserve(usize::try_from(model.columns()).unwrap_or(0));
        for slot in 0..model.columns() {
            let var = slot::Var::from_slot(slot);
            let raw_value = state.primal().value(var)?;
            let value = raw_value * scaling.column_factor(var);
            let Some(grid) = Vertex::grid(value) else {
                return Ok(Fit::Outside);
            };
            if Vertex::fits(model, scaling, state, var, raw_value, grid)? == Fit::Outside {
                return Ok(Fit::Outside);
            }
            self.columns.push(grid);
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
            if Vertex::fits(model, scaling, state, logical, raw_value, activity)? == Fit::Outside {
                return Ok(Fit::Outside);
            }
        }
        Ok(Fit::Within)
    }

    // Σ a_ij·x_j rounded down and up; None if it leaves the wide range.
    fn activity(
        &self,
        line: impl Iterator<Item = (slot::Var, i64)>,
    ) -> Result<Option<Interval>, session::InvariantError> {
        let mut low = wide::Wide::ZERO;
        let mut high = wide::Wide::ZERO;

        for (var, coefficient) in line {
            let interval =
                self.columns
                    .get(var.slot())
                    .copied()
                    .ok_or(session::InvariantError {
                        at: "vertex::activity",
                    })?;
            if interval.lower == wide::Wide::ZERO && interval.upper == wide::Wide::ZERO {
                continue;
            }
            let coefficient = i128::from(coefficient);
            let (from, to) = if coefficient < 0 {
                (interval.upper, interval.lower)
            } else {
                (interval.lower, interval.upper)
            };
            let terms = from
                .checked_mul_i128(coefficient)
                .zip(to.checked_mul_i128(coefficient));
            let Some(sums) =
                terms.and_then(|(from, to)| low.checked_add(from).zip(high.checked_add(to)))
            else {
                return Ok(None);
            };
            (low, high) = sums;
        }
        Ok(Some(Interval {
            lower: low,
            upper: high,
        }))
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
        let bounds = state.domain().bounds(var)?;
        let status = state.partition().status(var)?;
        let steering = match model.bounds(var) {
            Some(built) => model.steering_of(var).in_force(built, bounds),
            None => model.steering_of(var),
        };
        let free_interior = state.domain().is_free_interior(var, raw_value);
        let (sides, lower, upper) = match status {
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
        };
        if sides == BoundSides::None {
            return Ok(Fit::Within);
        }
        let exponent = policy::VERTEX_EXPONENT + scaling.primal_exponent(var);
        if sides == BoundSides::Both {
            if let Some(fit) = Vertex::near(interval, (lower, upper), exponent) {
                return Ok(fit);
            }
            return Ok(Vertex::far(interval, (lower, upper), exponent));
        }
        Ok(Vertex::far_sides(interval, (lower, upper), sides, exponent))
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
}
