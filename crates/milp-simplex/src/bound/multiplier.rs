//! Round duals to dyadic multipliers in scaled space, coarsening the grid rather than clamping, so the safe bound stays exact in integers.

use crate::engine::{self, tolerance};
use crate::index::{self, Key as _};
use crate::model::{self, row};
use crate::{bound, scale, slot};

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
    ) -> Result<Multipliers, engine::InvariantError> {
        let unknown = engine::InvariantError {
            at: "multiplier::from_listed",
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

    // `duals` are the scaled ỹ of each row in order, for an objective scaled by
    // 2^-objective_exponent; missing rows count as 0. Any multipliers give a valid bound, so NaN
    // rounds to 0 and the clamp only keeps a non-finite value inside i64.
    pub(crate) fn round(
        &mut self,
        scaling: &scale::Scaling,
        objective_exponent: i32,
        duals: impl Iterator<Item = f64> + Clone,
    ) -> Result<(), engine::InvariantError> {
        let coarsening = Multipliers::coarsening(duals.clone())?;
        let shift = tolerance::SAFE_SHIFT - coarsening;
        let grid = scale::Scaling::power(shift);
        let reach = tolerance::SAFE_MULTIPLIER_LIMIT * scale::Scaling::power(coarsening);
        let mut duals = duals;

        for ((row, rounded), exponent) in self
            .rounded
            .values_mut()
            .iter_mut()
            .enumerate()
            .zip(self.exponents.values_mut())
        {
            let row =
                slot::Row::from_slot(u32::try_from(row).map_err(|_| engine::InvariantError {
                    at: "multiplier::round",
                })?);
            let dual = duals.next().unwrap_or(0.0);
            let clamped = if dual.is_nan() {
                0.0
            } else {
                dual.clamp(-reach, reach)
            };

            *rounded = (clamped * grid).round_ties_even() as i64;
            *exponent = shift
                + scaling.exponent(row).ok_or(engine::InvariantError {
                    at: "multiplier::round",
                })?
                - objective_exponent;
        }

        self.list()
    }

    // Rounds a ray after normalising it by a power of two, which is exact; false when the ray is
    // zero or not finite, so there is nothing to certify.
    pub(crate) fn round_ray(
        &mut self,
        scaling: &scale::Scaling,
        ray: impl Iterator<Item = f64> + Clone,
    ) -> Result<bool, engine::InvariantError> {
        let largest = ray
            .clone()
            .fold(0.0, |largest: f64, value| largest.max(value.abs()));
        if !largest.is_normal() {
            return Ok(false);
        }

        let biased = i32::try_from((largest.to_bits() >> 52) & 0x7ff).map_err(|_| {
            engine::InvariantError {
                at: "multiplier::round_ray",
            }
        })?;
        let factor = scale::Scaling::power(Multipliers::RAY_EXPONENT - (biased - 1023));
        self.round(scaling, 0, ray.map(|value| value * factor))?;
        Ok(true)
    }

    // Zeroes every multiplier that would pick a steering side of its row's range, a positive one
    // the lower side and a negative one the upper, so neither the bound nor the multipliers
    // handed out rest on it. Any multipliers give a valid bound, so this only weakens it. A
    // model with no steering side is left as it was, listing included.
    pub(crate) fn clamp(&mut self, model: &model::Model) -> Result<(), engine::InvariantError> {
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

    pub(crate) fn negate(&mut self) -> Result<(), engine::InvariantError> {
        for rounded in self.rounded.values_mut() {
            *rounded = -*rounded;
        }

        self.list()
    }

    // How many powers of two the largest finite dual lies beyond the limit: halving every dual
    // that many times leaves the largest in [limit / 2, limit). Zero when it is within the limit.
    fn coarsening(duals: impl Iterator<Item = f64>) -> Result<i32, engine::InvariantError> {
        let largest = duals
            .filter(|dual| dual.is_finite())
            .fold(0.0, |largest: f64, dual| largest.max(dual.abs()));
        if largest < tolerance::SAFE_MULTIPLIER_LIMIT {
            return Ok(0);
        }

        Ok(Multipliers::binary_exponent(largest)?
            - Multipliers::binary_exponent(tolerance::SAFE_MULTIPLIER_LIMIT)?
            + 1)
    }

    // ⌊log2 |value|⌋ of a normal value, from its exponent bits.
    fn binary_exponent(value: f64) -> Result<i32, engine::InvariantError> {
        let biased =
            i32::try_from((value.to_bits() >> 52) & 0x7ff).map_err(|_| engine::InvariantError {
                at: "multiplier::binary_exponent",
            })?;
        Ok(biased - 1023)
    }

    fn list(&mut self) -> Result<(), engine::InvariantError> {
        let narrow = engine::InvariantError {
            at: "multiplier::list",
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

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use milp_exact::integer::Integer as _;
    use milp_exact::{integer, value, vast};

    use crate::bound::{evaluation, multiplier};
    use crate::engine::tolerance;
    use crate::index::{self, Key as _};
    use crate::model::{
        self, column, term, {builder, fixture},
    };
    use crate::{scale, slot, state};

    type Fraction = integer::Fraction<vast::Vast>;

    const COEFFICIENT: i64 = term::Coefficient::LIMIT;
    const BOUND: i64 = column::Bounds::LIMIT;

    fn vast_from_limbs(limbs: [u64; 6]) -> vast::Vast {
        let mut acc = vast::Vast::ZERO;
        for &limb in limbs.iter().rev() {
            acc = acc
                .checked_shl(64)
                .unwrap()
                .checked_add(&vast::Vast::from_i128(i128::from(limb)))
                .unwrap();
        }
        acc
    }

    fn rational(value: &value::Value) -> Fraction {
        let num = vast_from_limbs(value.magnitude());
        let num = match value.sign() {
            Ordering::Less => num.checked_neg().unwrap(),
            Ordering::Equal | Ordering::Greater => num,
        };
        let den = vast_from_limbs(value.denominator())
            .checked_shl(u32::from(value.exponent()))
            .unwrap();
        Fraction::new(num, den).unwrap()
    }

    fn integer(value: i64) -> Fraction {
        Fraction::integer(vast::Vast::from_i128(i128::from(value)))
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
        let limit = tolerance::SAFE_MULTIPLIER_LIMIT;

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
                rational(&value),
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
        let half_step = scale::Scaling::power(-tolerance::SAFE_SHIFT - 1);
        let mut multipliers = multiplier::Multipliers::new(1);

        multipliers
            .round(&scaling, 0, [0.75 + half_step].into_iter())
            .unwrap();

        let &[(row, multiplier)] = multipliers.listed() else {
            panic!("{:?}", multipliers.listed());
        };
        assert_eq!(row.get(), 0);
        assert_eq!(multiplier.numerator(), 3 << (tolerance::SAFE_SHIFT - 2));
        assert_eq!(i32::from(multiplier.exponent()), tolerance::SAFE_SHIFT + 2);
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
        assert_eq!(multiplier.numerator(), 3000 << (tolerance::SAFE_SHIFT - 2));
        assert_eq!(i32::from(multiplier.exponent()), tolerance::SAFE_SHIFT);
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
            (1_u64 << (tolerance::SAFE_SHIFT + 9)..1_u64 << (tolerance::SAFE_SHIFT + 10))
                .contains(&first.unsigned_abs())
        );
        assert_eq!(second, -first / 2);
    }
}
