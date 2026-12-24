//! Round duals to dyadic multipliers in scaled space, coarsening the grid rather than clamping, so the safe bound stays exact in integers.

use milp_core::index::{self, Key as _};
use milp_exact::integer;

use crate::model::{self, row};
use crate::{bound, scale, slot};
use crate::{policy, session};

// Row multipliers rounded for an exact bound. Each ỹ_i is rounded in scaled space, where the
// duals are O(1), on a 2^-SAFE_SHIFT grid: that grid is the f64 roundoff of such a dual, so
// rounding costs no more than the error ỹ already carries, whatever the row's coefficients. A
// dual beyond SAFE_MULTIPLIER_LIMIT coarsens the grid of every row by the same power of two,
// so the rounded values stay inside i64 without clamping it, which would weaken the bound.
// Each keeps the exponent that folds its row's and the objective's power-of-two scales back to
// model units, so the multiplier in model units is rounded · 2^-exponent exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Multipliers {
    rounded: index::Vec<slot::Row, i64>,
    exponents: index::Vec<slot::Row, i32>,
    listed: Vec<(row::Id, bound::Multiplier)>,
}

impl Multipliers {
    // A ray is scale-invariant, so it is first brought to a largest entry in [2^9, 2^10): on the
    // 2^-SAFE_SHIFT grid every entry then keeps its precision relative to the largest.
    const RAY_EXPONENT: i32 = 9;

    // The largest common denominator of a ray's entries over its largest one, and how near its
    // fraction each must be: the error of a sound basis solve, far below the gap between fractions
    // of such denominators.
    const RAY_DENOMINATOR: u64 = 1 << 20;
    const RAY_NEARNESS: f64 = 1e-13;

    pub(crate) fn new(rows: u32) -> Multipliers {
        let mut rounded = index::Vec::new();
        rounded.fill(rows, 0);
        let mut exponents = index::Vec::new();
        exponents.fill(rows, 0);

        Multipliers {
            rounded,
            exponents,
            listed: Vec::new(),
        }
    }

    // The multipliers a certificate lists, every other row at zero.
    pub(crate) fn from_listed(
        rows: u32,
        listed: &[(row::Id, bound::Multiplier)],
    ) -> Result<Multipliers, session::InvariantError> {
        let unknown = session::InvariantError {
            at: &"multiplier::from_listed",
        };
        let mut multipliers = Multipliers::new(rows);
        for &(row, multiplier) in listed {
            let row = slot::Row::from(row);
            *multipliers.rounded.get_mut(row).ok_or(unknown)? = multiplier.numerator();
            *multipliers.exponents.get_mut(row).ok_or(unknown)? = i32::from(multiplier.exponent());
        }

        multipliers.list()?;
        Ok(multipliers)
    }

    pub(crate) fn listed(&self) -> &[(row::Id, bound::Multiplier)] {
        &self.listed
    }

    // (row, rounded, exponent) for every row in order.
    pub(crate) fn terms(&self) -> impl Iterator<Item = (slot::Row, i64, i32)> + '_ {
        self.rounded
            .iter()
            .zip(self.exponents.values())
            .map(|((row, &rounded), &exponent)| (row, rounded, exponent))
    }

    // A row's rounded multiplier and exponent.
    pub(crate) fn term(&self, row: slot::Row) -> Option<(i64, i32)> {
        Some((*self.rounded.get(row)?, *self.exponents.get(row)?))
    }

    // Moves each listed row's multiplier by whole steps of its own grid, or none of them where one
    // leaves i64.
    pub(crate) fn step(
        &mut self,
        steps: impl Iterator<Item = (slot::Row, i64)> + Clone,
    ) -> Result<bool, session::InvariantError> {
        let unknown = session::InvariantError {
            at: &"multiplier::step",
        };
        for (row, step) in steps.clone() {
            if self
                .rounded
                .get(row)
                .ok_or(unknown)?
                .checked_add(step)
                .is_none()
            {
                return Ok(false);
            }
        }
        for (row, step) in steps {
            *self.rounded.get_mut(row).ok_or(unknown)? += step;
        }
        self.list()?;
        Ok(true)
    }

    // `duals` are the scaled ỹ of each row in order, for an objective scaled by
    // 2^-objective_exponent; missing rows count as 0. Any multipliers give a valid bound, so NaN
    // rounds to 0 and the clamp only keeps a non-finite value inside i64.
    pub(crate) fn round(
        &mut self,
        scaling: &scale::Scaling,
        objective_exponent: i32,
        duals: impl Iterator<Item = f64> + Clone,
    ) -> Result<(), session::InvariantError> {
        let coarsening = Multipliers::coarsening(duals.clone())?;
        let shift = policy::SAFE_SHIFT - coarsening;
        let grid = scale::Scaling::power(shift);
        let reach = policy::SAFE_MULTIPLIER_LIMIT * scale::Scaling::power(coarsening);
        let row_exps = scaling.row_exponents_slice();
        let mut duals = duals;

        for ((row, rounded), exponent) in self
            .rounded
            .values_mut()
            .iter_mut()
            .enumerate()
            .zip(self.exponents.values_mut())
        {
            let row_exp = *row_exps.get(row).ok_or(session::InvariantError {
                at: &"multiplier::round",
            })?;
            let dual = duals.next().unwrap_or(0.0);
            *rounded = if (dual.to_bits() << 1) == 0 || dual.is_nan() {
                0
            } else {
                (dual.clamp(-reach, reach) * grid).round_ties_even() as i64
            };
            *exponent = shift + row_exp - objective_exponent;
        }

        self.list()
    }

    // Rounds a ray after normalising it by a power of two, which is exact; false when the ray is
    // zero or not finite, so there is nothing to certify.
    pub(crate) fn round_ray(
        &mut self,
        scaling: &scale::Scaling,
        ray: impl Iterator<Item = f64> + Clone,
    ) -> Result<bool, session::InvariantError> {
        let largest = ray
            .clone()
            .fold(0.0, |largest: f64, value| largest.max(value.abs()));
        if !largest.is_normal() {
            return Ok(false);
        }

        let biased = i32::try_from((largest.to_bits() >> 52) & 0x7ff).map_err(|_| {
            session::InvariantError {
                at: &"multiplier::round_ray",
            }
        })?;
        let factor = scale::Scaling::power(Multipliers::RAY_EXPONENT - (biased - 1023));
        self.round(scaling, 0, ray.map(|value| value * factor))?;
        Ok(true)
    }

    // Rounds a ray to the small whole numbers it is proportional to in model units; false when it is
    // not near any. A power-of-two grid holds no ratio such as 1 : 9, so on it a column the ray
    // cancels keeps a residue, which proves nothing if that column has a steering side.
    pub(crate) fn round_ray_whole(
        &mut self,
        scaling: &scale::Scaling,
        ray: impl Iterator<Item = f64> + Clone,
    ) -> Result<bool, session::InvariantError> {
        let ray = ray
            .zip(scaling.row_exponents_slice())
            .map(|(value, &exponent)| value * scale::Scaling::power(-exponent));
        // The largest of values does not see one that is not a number.
        if ray.clone().any(|value| !value.is_finite()) {
            return Ok(false);
        }
        let largest = ray
            .clone()
            .fold(0.0, |largest: f64, value| largest.max(value.abs()));
        if !largest.is_normal() {
            return Ok(false);
        }

        let mut common = 1_u64;
        for value in ray.clone() {
            let Some(denominator) = denominator(value / largest) else {
                return Ok(false);
            };
            common *= denominator / integer::gcd_u64(common, denominator);
            if common > Multipliers::RAY_DENOMINATOR {
                return Ok(false);
            }
        }
        for ((rounded, exponent), value) in self
            .rounded
            .values_mut()
            .iter_mut()
            .zip(self.exponents.values_mut())
            .zip(ray)
        {
            *rounded = (value / largest * common as f64).round_ties_even() as i64;
            *exponent = 0;
        }
        self.list()?;
        Ok(true)
    }

    // Zeroes every multiplier that would pick a steering side of its row's range, a positive one
    // the lower side and a negative one the upper, so neither the bound nor the multipliers
    // handed out rest on it. Any multipliers give a valid bound, so this only weakens it. A
    // model with no steering side is left as it was, listing included.
    pub(crate) fn clamp(&mut self, model: &model::Model) -> Result<(), session::InvariantError> {
        if !model.steered() {
            return Ok(());
        }

        let mut zeroed = false;
        for (rounded, range) in self
            .rounded
            .values_mut()
            .iter_mut()
            .zip(model.ranges().values())
        {
            if range.steering().picked((*rounded).cmp(&0)) {
                *rounded = 0;
                zeroed = true;
            }
        }
        if zeroed { self.list() } else { Ok(()) }
    }

    // Whether any multiplier picks a steering side of its row's range.
    pub(crate) fn lean_on_steering(&self, model: &model::Model) -> bool {
        self.rounded
            .values()
            .iter()
            .zip(model.ranges().values())
            .any(|(rounded, range)| range.steering().picked(rounded.cmp(&0)))
    }

    pub(crate) fn negate(&mut self) -> Result<(), session::InvariantError> {
        for rounded in self.rounded.values_mut() {
            *rounded = -*rounded;
        }

        self.list()
    }

    // How many powers of two the largest finite dual lies beyond the limit: halving every dual
    // that many times leaves the largest in [limit / 2, limit). Zero when it is within the limit.
    fn coarsening(duals: impl Iterator<Item = f64>) -> Result<i32, session::InvariantError> {
        let largest = duals
            .filter(|dual| dual.is_finite())
            .fold(0.0, |largest: f64, dual| largest.max(dual.abs()));
        if largest < policy::SAFE_MULTIPLIER_LIMIT {
            return Ok(0);
        }

        Ok(Multipliers::binary_exponent(largest)?
            - Multipliers::binary_exponent(policy::SAFE_MULTIPLIER_LIMIT)?
            + 1)
    }

    // ⌊log2 |value|⌋ of a normal value, from its exponent bits.
    fn binary_exponent(value: f64) -> Result<i32, session::InvariantError> {
        let biased = i32::try_from((value.to_bits() >> 52) & 0x7ff).map_err(|_| {
            session::InvariantError {
                at: &"multiplier::binary_exponent",
            }
        })?;
        Ok(biased - 1023)
    }

    fn list(&mut self) -> Result<(), session::InvariantError> {
        let narrow = session::InvariantError {
            at: &"multiplier::list",
        };

        self.listed.clear();
        for ((row, &rounded), &exponent) in self.rounded.iter().zip(self.exponents.values()) {
            if rounded == 0 {
                continue;
            }

            let id = row::Id::new(u32::try_from(row.slot()).map_err(|_| narrow)?);
            let exponent = i16::try_from(exponent).map_err(|_| narrow)?;
            self.listed
                .push((id, bound::Multiplier::new(rounded, exponent)));
        }
        Ok(())
    }
}

// The denominator of the first continued-fraction convergent near `ratio`, which is at most 1 in
// magnitude; none when it exceeds the limit.
fn denominator(ratio: f64) -> Option<u64> {
    let target = ratio.abs();
    let (mut before, mut current) = ((1.0, 0.0), (0.0, 1.0));
    let mut rest = target;
    while (target - current.0 / current.1).abs() > Multipliers::RAY_NEARNESS {
        let inverse = rest.recip();
        let whole = inverse.floor();
        rest = inverse - whole;
        let next = (whole * current.0 + before.0, whole * current.1 + before.1);
        (before, current) = (current, next);
        if current.1.is_nan() || current.1 > Multipliers::RAY_DENOMINATOR as f64 {
            return None;
        }
    }
    Some(current.1 as u64)
}

#[cfg(test)]
mod tests {
    use milp_core::index::{self, Key as _};
    use milp_exact::integer::Integer as _;
    use milp_exact::{integer, vast};

    use crate::bound::{evaluation, multiplier, tests as bound_tests};
    use crate::model::{
        self, column, row, term, {builder, fixture},
    };
    use crate::policy;
    use crate::{scale, slot, state};

    type Fraction = integer::Fraction<vast::Vast>;

    const COEFFICIENT: i64 = term::Coefficient::LIMIT;
    const BOUND: i64 = column::Bounds::LIMIT;

    fn integer(value: i64) -> Fraction {
        Fraction::integer(vast::Vast::from_i128(i128::from(value)))
    }

    #[test]
    fn denominators_are_the_smallest_a_ratio_is_near() {
        for (ratio, expected) in [
            (0.0, 1),
            (1e-17, 1),
            (-1.0, 1),
            (-2.0 / 9.0, 9),
            (355.0 / 1130.0, 226),
        ] {
            assert_eq!(super::denominator(ratio), Some(expected), "{ratio}");
        }
        assert_eq!(super::denominator(std::f64::consts::FRAC_1_PI), None);
    }

    #[test]
    fn a_ray_with_an_entry_that_is_not_finite_is_near_no_whole_numbers() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        for _ in 0..3 {
            let range = row::Range::AtMost(1);
            builder.row(fixture::terms([(x, 1)]), range).unwrap();
        }
        let (builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut multipliers = multiplier::Multipliers::new(3);
        let mut whole = |ray: [f64; 3]| {
            multipliers
                .round_ray_whole(&scaling, ray.into_iter())
                .unwrap()
        };
        assert!(whole([1.0, -9.0, 0.0]));
        for odd in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!whole([1.0, odd, 0.0]), "{odd}");
        }
    }

    // Σ_i min(y_i L_i, y_i U_i) + Σ_j min(r_j l_j, r_j u_j) with r = c − Aᵀy, in exact fractions,
    // from the listed multipliers in model units.
    fn reference(
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        multipliers: &multiplier::Multipliers,
        costs: &[i64],
    ) -> Fraction {
        let mut y = vec![Fraction::ZERO; model.rows() as usize];
        for (row, multiplier) in multipliers.listed() {
            let num = vast::Vast::from_i128(i128::from(multiplier.numerator()));
            let exp = i32::from(multiplier.exponent());
            *y.get_mut(row.get() as usize).unwrap() = if exp >= 0 {
                let den = vast::Vast::ONE
                    .checked_shl(u32::try_from(exp).unwrap())
                    .unwrap();
                Fraction::new(num, den).unwrap()
            } else {
                let scaled = num.checked_shl(u32::try_from(-exp).unwrap()).unwrap();
                Fraction::integer(scaled)
            };
        }
        let lower_of = |value: Fraction, bounds: column::Bounds| {
            let at_lower = value.scaled(bounds.lower()).unwrap();
            let at_upper = value.scaled(bounds.upper()).unwrap();
            let lhs = at_lower
                .numerator()
                .checked_mul(&at_upper.denominator())
                .unwrap();
            let rhs = at_upper
                .numerator()
                .checked_mul(&at_lower.denominator())
                .unwrap();
            if lhs <= rhs { at_lower } else { at_upper }
        };

        let mut total = Fraction::ZERO;
        for (row, &value) in y.iter().enumerate() {
            let logical = slot::Var::from_slot(model.columns() + u32::try_from(row).unwrap());
            total = total
                .checked_add(lower_of(value, *boxes.get(logical).unwrap()))
                .unwrap();
        }
        for (column, &cost) in costs.iter().enumerate() {
            let mut reduced = integer(cost);
            for (row, value) in model
                .by_column()
                .line(u32::try_from(column).unwrap())
                .unwrap()
            {
                let term = y.get(row.slot()).unwrap().scaled(value).unwrap();
                reduced = reduced.checked_sub(term).unwrap();
            }
            total = total
                .checked_add(lower_of(
                    reduced,
                    *boxes
                        .get(slot::Var::from_slot(u32::try_from(column).unwrap()))
                        .unwrap(),
                ))
                .unwrap();
        }
        total
    }

    // Columns at the bound limit in two rows, one of unit coefficients and one at the coefficient
    // limit, and a cost at the cost limit on the one column narrow enough for the objective to stay
    // representable as a row: the row exponents span their whole range, the objective exponent is
    // at its largest, and the duals sit at the multiplier limit.
    fn extreme() -> (model::Model, Vec<i64>) {
        let mut builder = builder::Builder::new();
        let columns = [
            builder.column(fixture::bounds(-BOUND, BOUND)).unwrap(),
            builder.column(fixture::bounds(0, 1 << 6)).unwrap(),
            builder.column(fixture::bounds(-BOUND, BOUND)).unwrap(),
        ];
        builder
            .row(
                fixture::terms([(columns[0], 1), (columns[1], -1)]),
                fixture::between(-BOUND, BOUND),
            )
            .unwrap();
        builder
            .row(
                fixture::terms([(columns[0], COEFFICIENT), (columns[2], -COEFFICIENT)]),
                fixture::between(-BOUND, BOUND),
            )
            .unwrap();
        let costs = vec![0, COEFFICIENT, 0];
        let (builder, _) = builder
            .objective(fixture::terms([(columns[1], COEFFICIENT)]))
            .unwrap();

        (builder.build(), costs)
    }

    #[test]
    fn the_safe_bound_at_the_magnitude_limits_is_some_and_exact() {
        let (model, costs) = extreme();
        let scaling = scale::Scaling::new(&model);
        let state = state::State::slack(&model, &scaling);
        let objective = model.objective(state.costs().objective()).unwrap();
        let exponent = scaling.objective_exponent(objective);
        let limit = policy::SAFE_MULTIPLIER_LIMIT;

        for duals in [[limit, -limit], [-limit, limit], [limit, limit]] {
            let mut multipliers = multiplier::Multipliers::new(model.rows());
            multipliers
                .round(&scaling, exponent, duals.into_iter())
                .unwrap();
            let mut evaluation = evaluation::Evaluation::new(model.rows(), model.columns());

            let value = evaluation
                .evaluate(&multipliers, &model, state.domain().boxes(), objective)
                .value()
                .unwrap();

            assert_eq!(
                bound_tests::rational(&value),
                reference(&model, state.domain().boxes(), &multipliers, &costs),
                "{duals:?}"
            );
        }
    }

    #[test]
    fn rounding_is_to_even_on_the_grid_and_folds_the_scales_exactly() {
        let mut builder = builder::Builder::new();
        let column = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(fixture::terms([(column, 4)]), fixture::between(0, 4))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let half_step = scale::Scaling::power(-policy::SAFE_SHIFT - 1);
        let mut multipliers = multiplier::Multipliers::new(1);

        multipliers
            .round(&scaling, 0, [0.75 + half_step].into_iter())
            .unwrap();

        let &[(row, multiplier)] = multipliers.listed() else {
            panic!("{:?}", multipliers.listed());
        };
        assert_eq!(row.get(), 0);
        assert_eq!(multiplier.numerator(), 3 << (policy::SAFE_SHIFT - 2));
        assert_eq!(i32::from(multiplier.exponent()), policy::SAFE_SHIFT + 2);
    }

    // A dual beyond the limit is never clamped, which would weaken the bound: the grid coarsens by
    // the powers of two it lies beyond, and the multiplier keeps its value exactly.
    #[test]
    fn a_dual_beyond_the_limit_coarsens_the_grid_instead_of_being_clamped() {
        let mut builder = builder::Builder::new();
        let column = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(fixture::terms([(column, 4)]), fixture::between(0, 4))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut multipliers = multiplier::Multipliers::new(1);

        multipliers
            .round(&scaling, 0, [3000.0].into_iter())
            .unwrap();

        let &[(_, multiplier)] = multipliers.listed() else {
            panic!("{:?}", multipliers.listed());
        };
        assert_eq!(multiplier.numerator(), 3000 << (policy::SAFE_SHIFT - 2));
        assert_eq!(i32::from(multiplier.exponent()), policy::SAFE_SHIFT);
    }

    #[test]
    fn a_ray_is_normalised_by_a_power_of_two_before_rounding() {
        let (model, _) = extreme();
        let scaling = scale::Scaling::new(&model);
        let mut multipliers = multiplier::Multipliers::new(model.rows());

        assert!(
            !multipliers
                .round_ray(&scaling, [0.0, 0.0].into_iter())
                .unwrap()
        );
        assert!(
            multipliers
                .round_ray(&scaling, [3e-12, -1.5e-12].into_iter())
                .unwrap()
        );

        let rounded: Vec<i64> = multipliers.terms().map(|(_, rounded, _)| rounded).collect();
        let &[first, second] = rounded.as_slice() else {
            panic!("{rounded:?}");
        };
        assert!(
            (1_u64 << (policy::SAFE_SHIFT + 9)..1_u64 << (policy::SAFE_SHIFT + 10))
                .contains(&first.unsigned_abs())
        );
        assert_eq!(second, -first / 2);
    }
}
