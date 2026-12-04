//! Exact rational scaling of an MPS model into integer data with representability reporting.
//!
//! Computes continuous-column scales, per-row LCM/GCD multipliers, and an objective scale in exact
//! rationals so feasible sets and objective values are preserved identically without floating-point
//! rounding.

pub mod factors {
    //! Per-column, per-row, and objective exact rational scaling factors.
    //!
    //! Computes exact LCM/GCD scaling factors so continuous variable bounds, constraint coefficients,
    //! right-hand sides, and objective costs enter exact integer arithmetic without floating-point
    //! rounding.

    use num_bigint::BigInt;
    use num_integer::Integer as _;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

    use crate::entry::{self, BOUND_LIMIT, unrepresentable};
    use crate::instance;
    use crate::mps;

    /// Exact scaling factor and integer bounds for one column.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Column {
        kind: instance::Kind,
        scale: BigInt,
        lower: Option<BigInt>,
        upper: Option<BigInt>,
        rounded: u64,
    }

    impl Column {
        /// Derives the column's kind, bound-clearing scale, and scaled bounds under `integrality`.
        pub fn of(
            kind: instance::Kind,
            lower: Option<BigRational>,
            upper: Option<BigRational>,
            integrality: entry::Integrality,
        ) -> Column {
            let fractional = [&lower, &upper]
                .into_iter()
                .flatten()
                .any(|side| !side.is_integer());
            let kind = match (kind, integrality, fractional) {
                (instance::Kind::Integer, entry::Integrality::Relaxed, true) => {
                    instance::Kind::Continuous
                }
                (kind, _, _) => kind,
            };
            if kind == instance::Kind::Integer {
                return Column {
                    kind,
                    scale: BigInt::one(),
                    rounded: [&lower, &upper]
                        .into_iter()
                        .flatten()
                        .filter(|side| !side.is_integer())
                        .count() as u64,
                    lower: lower.map(|lower| lower.ceil().to_integer()),
                    upper: upper.map(|upper| upper.floor().to_integer()),
                };
            }

            let scale = [&lower, &upper]
                .into_iter()
                .flatten()
                .fold(BigInt::one(), |scale, side| scale.lcm(side.denom()));
            let scaled = |side: BigRational| (side * &scale).to_integer();

            Column {
                kind,
                lower: lower.map(scaled),
                upper: upper.map(scaled),
                scale,
                rounded: 0,
            }
        }

        /// Variable integrality kind after optional relaxation.
        pub fn kind(&self) -> instance::Kind {
            self.kind
        }

        /// Exact positive integer scale factor `s` such that `x' = s * x`.
        pub fn scale(&self) -> &BigInt {
            &self.scale
        }

        /// Scaled lower bound, or `None` if free.
        pub fn lower(&self) -> Option<&BigInt> {
            self.lower.as_ref()
        }

        /// Scaled upper bound, or `None` if free.
        pub fn upper(&self) -> Option<&BigInt> {
            self.upper.as_ref()
        }

        /// Number of fractional bounds rounded inward by integrality.
        pub fn rounded(&self) -> u64 {
            self.rounded
        }

        /// Returns `true` if inward integer rounding left `lower > upper`.
        pub fn emptied(&self) -> bool {
            self.rounded > 0
                && matches!((&self.lower, &self.upper), (Some(lower), Some(upper)) if lower > upper)
        }

        /// Largest magnitude among finite bounds within `BOUND_LIMIT`.
        pub fn reach(&self) -> Option<BigInt> {
            let limit = BigInt::from(BOUND_LIMIT);

            [&self.lower, &self.upper]
                .into_iter()
                .flatten()
                .map(BigInt::abs)
                .filter(|side| *side <= limit)
                .max()
        }

        /// Number of finite bounds exceeding `BOUND_LIMIT`.
        pub fn checked(&self) -> u64 {
            let limit = BigInt::from(BOUND_LIMIT);

            [&self.lower, &self.upper]
                .into_iter()
                .flatten()
                .filter(|side| side.abs() > limit)
                .count() as u64
        }
    }

    /// Exact scaling factor and representability summary for the primary objective.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Objective {
        sigma: BigRational,
        least: BigRational,
        largest: (BigInt, BigInt),
        at: Option<usize>,
        activity: BigInt,
        free: u64,
        constant: BigRational,
        offset: Result<i128, unrepresentable::Unrepresentable>,
    }

    impl Objective {
        /// Derives objective scaling from column-scaled `(column, cost, reach)` triples, constant
        /// term, and optimization `sense`.
        pub fn new(
            costs: &[(usize, BigRational, Option<BigInt>)],
            constant: &BigRational,
            sense: mps::Sense,
        ) -> Objective {
            let multiple = costs.iter().fold(BigInt::one(), |multiple, (_, cost, _)| {
                match cost.denom().is_one() {
                    true => multiple,
                    false => multiple.lcm(cost.denom()),
                }
            });
            let whole: Vec<(usize, BigInt, &Option<BigInt>)> = costs
                .iter()
                .map(|(column, cost, reach)| {
                    (*column, (cost * &multiple).to_integer().abs(), reach)
                })
                .collect();
            let divisor =
                whole.iter().fold(BigInt::zero(), |divisor, (_, cost, _)| {
                    match divisor.is_one() {
                        true => divisor,
                        false => divisor.gcd(cost),
                    }
                });
            let divisor = match divisor.is_zero() {
                true => BigInt::one(),
                false => divisor,
            };
            let (at, largest) = whole.iter().fold(
                (None, BigInt::zero()),
                |(at, largest), (column, cost, _)| match *cost > largest {
                    true => (Some(*column), cost.clone()),
                    false => (at, largest),
                },
            );
            let least = BigRational::new(multiple.clone(), divisor.clone());
            let fits = multiple.is_one()
                && largest <= BigInt::from(1_i64 << unrepresentable::Unrepresentable::COEFFICIENT);
            let sigma = match fits {
                true => BigRational::one(),
                false => least.clone(),
            };
            let activity = whole
                .iter()
                .filter_map(|(_, cost, reach)| reach.as_ref().map(|reach| cost / &divisor * reach))
                .fold(BigInt::zero(), |sum, term| sum + term);
            let scaled = constant * &sigma;
            let offset = match (scaled.is_integer(), sense) {
                (true, mps::Sense::Minimise) => scaled.to_integer().to_i128(),
                (true, mps::Sense::Maximise) => (-scaled.to_integer()).to_i128(),
                (false, _) => None,
            }
            .ok_or(unrepresentable::Unrepresentable::Offset {
                bits: scaled.numer().bits().max(scaled.denom().bits()),
            });

            Objective {
                largest: (
                    &largest / &divisor,
                    match fits {
                        true => largest.clone(),
                        false => &largest / &divisor,
                    },
                ),
                at,
                activity,
                free: costs.iter().filter(|(_, _, reach)| reach.is_none()).count() as u64,
                constant: constant * &least,
                offset,
                sigma,
                least,
            }
        }

        /// Applied objective scale factor (`1` when costs are already whole and fit).
        pub fn sigma(&self) -> &BigRational {
            &self.sigma
        }

        /// Minimal exact scale factor yielding coprime integer costs.
        pub fn least(&self) -> &BigRational {
            &self.least
        }

        /// Largest cost magnitude on the coprime integer costs.
        pub fn cost(&self) -> &BigInt {
            &self.largest.0
        }

        /// Worst-case objective activity magnitude over finite column bounds.
        pub fn activity(&self) -> &BigInt {
            &self.activity
        }

        /// Count of costed columns with no finite bound within `BOUND_LIMIT`.
        pub fn free(&self) -> u64 {
            self.free
        }

        /// Objective constant scaled by `least`.
        pub fn constant(&self) -> &BigRational {
            &self.constant
        }

        /// Scaled objective constant in the minimized sense, or an overflow diagnostic.
        pub fn offset(&self) -> Result<i128, unrepresentable::Unrepresentable> {
            self.offset.clone()
        }

        /// Returns the first objective cost or constant exceeding solver limits, if any.
        pub fn unrepresentable(
            &self,
            column: impl Fn(usize) -> (String, BigInt),
        ) -> Option<unrepresentable::Unrepresentable> {
            let limit = BigInt::from(1_i64 << unrepresentable::Unrepresentable::COEFFICIENT);
            if self.largest.1 > limit {
                let (name, scale) = self.at.map(&column).unwrap_or_default();
                let scale = match (self.sigma.is_one(), scale.is_one() || scale.is_zero()) {
                    (true, false) => unrepresentable::Scale::of(
                        &BigRational::from_integer(scale),
                        unrepresentable::Source::Column,
                    ),
                    _ => {
                        unrepresentable::Scale::of(&self.sigma, unrepresentable::Source::Objective)
                    }
                };
                return Some(unrepresentable::Unrepresentable::Cost {
                    column: name,
                    bits: self.largest.1.bits(),
                    limit: unrepresentable::Unrepresentable::COEFFICIENT,
                    scale,
                });
            }

            self.offset.clone().err()
        }
    }

    /// Exact scaling multiplier and representability summary for one constraint row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Row {
        index: usize,
        multiple: BigInt,
        least: BigRational,
        multiplier: BigRational,
        largest: (BigInt, BigInt),
        at: Option<usize>,
        sides: Vec<(BigInt, BigInt)>,
        activity: BigInt,
    }

    impl Row {
        /// Derives exact scaling for constraint row `index` from its LCM `multiple`, coefficient
        /// `(divisor, largest, column)`, activity reach, and `(lower, upper)` right-hand sides.
        pub fn new(
            index: usize,
            multiple: BigInt,
            (divisor, largest, at): (BigInt, BigInt, Option<usize>),
            activity: BigInt,
            (lower, upper): (Option<BigRational>, Option<BigRational>),
        ) -> Row {
            let whole: Vec<BigInt> = [lower, upper]
                .into_iter()
                .flatten()
                .map(|side| (side * &multiple).to_integer())
                .collect();
            let divisor = whole
                .iter()
                .fold(divisor, |divisor, side| match divisor.is_one() {
                    true => divisor,
                    false => divisor.gcd(side),
                });
            let divisor = match divisor.is_zero() {
                true => BigInt::one(),
                false => divisor,
            };
            let fits = multiple.is_one()
                && largest <= BigInt::from(1_i64 << unrepresentable::Unrepresentable::COEFFICIENT);
            let multiplier = match fits {
                true => BigRational::one(),
                false => BigRational::new(multiple.clone(), divisor.clone()),
            };
            let stored = |value: &BigInt| match fits {
                true => value.clone(),
                false => value / &divisor,
            };

            Row {
                index,
                largest: (&largest / &divisor, stored(&largest)),
                at,
                sides: whole
                    .iter()
                    .map(|side| (side.abs() / &divisor, stored(side)))
                    .collect(),
                activity: activity / &divisor,
                least: BigRational::new(multiple.clone(), divisor.clone()),
                multiplier,
                multiple,
            }
        }

        /// File row index.
        pub fn index(&self) -> usize {
            self.index
        }

        /// Applied rational row multiplier (`1` when whole and within coefficient limits).
        pub fn multiplier(&self) -> &BigRational {
            &self.multiplier
        }

        /// Minimal exact multiplier yielding coprime integer coefficients and sides.
        pub fn least(&self) -> &BigRational {
            &self.least
        }

        /// Least common multiple of all denominators appearing in the row.
        pub fn multiple(&self) -> &BigInt {
            &self.multiple
        }

        /// Largest coefficient magnitude on the coprime integer row.
        pub fn coefficient(&self) -> &BigInt {
            &self.largest.0
        }

        /// Magnitudes of finite right-hand sides on the coprime integer row.
        pub fn sides(&self) -> impl Iterator<Item = &BigInt> {
            self.sides.iter().map(|(least, _)| least)
        }

        /// Worst-case row activity magnitude over finite column bounds.
        pub fn activity(&self) -> &BigInt {
            &self.activity
        }

        /// Returns the first coefficient or side of this row exceeding solver limits, if any.
        pub fn unrepresentable(
            &self,
            row: &str,
            column: impl Fn(usize) -> (String, BigInt),
        ) -> Option<unrepresentable::Unrepresentable> {
            let coefficient = BigInt::from(1_i64 << unrepresentable::Unrepresentable::COEFFICIENT);
            let side = BigInt::from(1_i64 << unrepresentable::Unrepresentable::SIDE);
            let multiplied = !self.multiplier.is_one();
            let largest = &self.largest.1;
            if *largest > coefficient {
                let (name, scale) = self.at.map(&column).unwrap_or_default();
                let scale = match (multiplied, scale.is_one() || scale.is_zero()) {
                    (false, false) => unrepresentable::Scale::of(
                        &BigRational::from_integer(scale),
                        unrepresentable::Source::Column,
                    ),
                    _ => unrepresentable::Scale::of(&self.multiplier, unrepresentable::Source::Row),
                };
                return Some(unrepresentable::Unrepresentable::Coefficient {
                    row: row.to_owned(),
                    column: name,
                    bits: largest.bits(),
                    limit: unrepresentable::Unrepresentable::COEFFICIENT,
                    scale,
                });
            }

            self.sides
                .iter()
                .map(|(_, stored)| stored.abs())
                .find(|stored| (multiplied && *stored > side) || stored.to_i64().is_none())
                .map(|stored| unrepresentable::Unrepresentable::Side {
                    row: row.to_owned(),
                    bits: stored.bits(),
                    limit: unrepresentable::Unrepresentable::SIDE,
                    scale: unrepresentable::Scale::of(
                        &self.multiplier,
                        unrepresentable::Source::Row,
                    ),
                })
        }
    }
}

use num_bigint::BigInt;
use num_integer::Integer as _;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::decimal;

use crate::entry::{self, unrepresentable};
use crate::mps;

/// Complete exact rational scaling plan for an MPS file, plus representability summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scaling {
    columns: Vec<factors::Column>,
    rows: Vec<factors::Row>,
    objective: factors::Objective,
    unrepresentable: Option<unrepresentable::Unrepresentable>,
    report: Report,
}

impl Scaling {
    /// Computes exact column, row, and objective scaling factors for `read` under `integrality`.
    pub fn of(read: &mps::Mps, integrality: entry::Integrality) -> Result<Scaling, entry::Error> {
        let boxes = read.boxes()?;
        let sides = read.sides()?;
        let exact = |side: &Option<decimal::Decimal>| side.as_ref().map(decimal::Decimal::rational);
        let columns: Vec<factors::Column> = boxes
            .iter()
            .zip(read.kinds())
            .map(|((lower, upper), kind)| {
                factors::Column::of(kind, exact(lower), exact(upper), integrality)
            })
            .collect();
        let constraint = |index: usize| {
            read.rows()
                .get(index)
                .is_some_and(|listed| listed.kind != mps::Kind::Free)
        };
        let objective = read.objective();
        let whole_integer = |value: &decimal::Decimal| -> Option<BigInt> {
            let exponent = u32::try_from(value.exponent()).ok()?;
            Some(match exponent {
                0 => value.mantissa(),
                power => value.mantissa() * BigInt::from(10).pow(power),
            })
        };
        let scaled =
            |column: &factors::Column, value: &decimal::Decimal| match column.scale().is_one() {
                true => value.rational(),
                false => value.rational() / column.scale(),
            };

        let mut multiples: Vec<BigInt> = sides
            .iter()
            .map(|(lower, upper)| {
                [exact(lower), exact(upper)].into_iter().flatten().fold(
                    BigInt::one(),
                    |multiple, side| match side.denom().is_one() {
                        true => multiple,
                        false => multiple.lcm(side.denom()),
                    },
                )
            })
            .collect();
        for (listed, column) in read.columns().iter().zip(&columns) {
            let unit_scale = column.scale().is_one();
            for entry in listed.entries.iter().filter(|entry| !entry.value.is_zero()) {
                if !constraint(entry.row) || (unit_scale && entry.value.exponent() >= 0) {
                    continue;
                }
                let value = scaled(column, &entry.value);
                if let Some(multiple) = multiples.get_mut(entry.row)
                    && !value.denom().is_one()
                {
                    *multiple = multiple.lcm(value.denom());
                }
            }
        }

        let mut whole: Vec<(BigInt, BigInt, Option<usize>, BigInt)> = multiples
            .iter()
            .map(|_| (BigInt::zero(), BigInt::zero(), None, BigInt::zero()))
            .collect();
        let mut costs = Vec::new();
        for (at, (listed, column)) in read.columns().iter().zip(&columns).enumerate() {
            let reach = column.reach();
            let unit_scale = column.scale().is_one();
            for entry in listed.entries.iter().filter(|entry| !entry.value.is_zero()) {
                if objective == Some(entry.row) {
                    costs.push((at, scaled(column, &entry.value), reach.clone()));
                    continue;
                }
                let (Some((divisor, largest, of, activity)), Some(multiple), true) = (
                    whole.get_mut(entry.row),
                    multiples.get(entry.row),
                    constraint(entry.row),
                ) else {
                    continue;
                };
                let number = match unit_scale.then(|| whole_integer(&entry.value)).flatten() {
                    Some(integer) if multiple.is_one() => integer.abs(),
                    Some(integer) => (integer * multiple).abs(),
                    None => (scaled(column, &entry.value) * multiple).to_integer().abs(),
                };
                if !divisor.is_one() {
                    *divisor = divisor.gcd(&number);
                }
                if let Some(reach) = &reach {
                    *activity += &number * reach;
                }
                if number > *largest {
                    (*largest, *of) = (number, Some(at));
                }
            }
        }
        let rows: Vec<factors::Row> = multiples
            .into_iter()
            .zip(whole)
            .zip(&sides)
            .enumerate()
            .filter(|(index, _)| constraint(*index))
            .map(
                |(index, ((multiple, (divisor, largest, of, activity)), (lower, upper)))| {
                    factors::Row::new(
                        index,
                        multiple,
                        (divisor, largest, of),
                        activity,
                        (exact(lower), exact(upper)),
                    )
                },
            )
            .collect();
        let objective = factors::Objective::new(&costs, &read.constant().rational(), read.sense());

        let unrepresentable = Scaling::unrepresentable_of(read, &columns, &rows, &objective);
        let report = Report::of(read, &columns, &rows, &objective);

        Ok(Scaling {
            columns,
            rows,
            objective,
            unrepresentable,
            report,
        })
    }

    /// Per-column scaling factors in file order.
    pub fn columns(&self) -> &[factors::Column] {
        &self.columns
    }

    /// Exact multiplier of row `index` (`1` for free rows).
    pub fn multiplier(&self, index: usize) -> BigRational {
        self.rows
            .binary_search_by_key(&index, factors::Row::index)
            .ok()
            .and_then(|slot| self.rows.get(slot))
            .map_or_else(BigRational::one, |row| row.multiplier().clone())
    }

    /// Primary objective scaling summary.
    pub fn objective(&self) -> &factors::Objective {
        &self.objective
    }

    /// First scaled value exceeding fixed-width solver limits, if any.
    pub fn unrepresentable(&self) -> Option<&unrepresentable::Unrepresentable> {
        self.unrepresentable.as_ref()
    }

    /// Detailed bit-width and scaling statistics across the file.
    pub fn report(&self) -> &Report {
        &self.report
    }

    /// Returns `true` if every column, row, and objective scale is `1` and the offset is `0`.
    pub fn identity(&self) -> bool {
        self.columns.iter().all(|column| column.scale().is_one())
            && self.rows.iter().all(|row| row.multiplier().is_one())
            && self.objective.sigma().is_one()
            && self.objective.offset() == Ok(0)
    }

    fn unrepresentable_of(
        read: &mps::Mps,
        columns: &[factors::Column],
        rows: &[factors::Row],
        objective: &factors::Objective,
    ) -> Option<unrepresentable::Unrepresentable> {
        let name = |at: usize| {
            read.columns()
                .get(at)
                .map_or_else(String::new, |listed| listed.name.clone())
        };
        let named = |at: usize| {
            (
                name(at),
                columns
                    .get(at)
                    .map_or_else(BigInt::one, |column| column.scale().clone()),
            )
        };
        let limit = BigInt::from(1_i64 << unrepresentable::Unrepresentable::SIDE);
        let bound = columns.iter().enumerate().find_map(|(at, column)| {
            let scaled = !column.scale().is_one();
            [column.lower(), column.upper()]
                .into_iter()
                .flatten()
                .map(BigInt::abs)
                .find(|side| (scaled && *side > limit) || side.to_i64().is_none())
                .map(|side| unrepresentable::Unrepresentable::Bound {
                    column: name(at),
                    bits: side.bits(),
                    limit: unrepresentable::Unrepresentable::SIDE,
                    scale: unrepresentable::Scale::of(
                        &BigRational::from_integer(column.scale().clone()),
                        unrepresentable::Source::Column,
                    ),
                })
        });

        bound
            .or_else(|| {
                rows.iter().find_map(|row| {
                    let listed = read
                        .rows()
                        .get(row.index())
                        .map_or("", |listed| listed.name.as_str());
                    row.unrepresentable(listed, named)
                })
            })
            .or_else(|| objective.unrepresentable(named))
    }
}

/// Bit-width and scaling diagnostics collected across all columns, rows, and the objective.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Number of continuous columns scaled by a factor greater than `1`.
    pub columns_scaled: u64,
    /// Maximum bit width among continuous column scales.
    pub column_bits: u64,
    /// Number of constraint rows requiring a denominator-clearing multiple greater than `1`.
    pub rows_scaled: u64,
    /// Maximum bit width among row denominator LCMs.
    pub row_bits: u64,
    /// Maximum bit width among net coprime row multipliers.
    pub net_bits: u64,
    /// Maximum bit width among coprime integer constraint coefficients.
    pub coefficient_bits: u64,
    /// Name of the row attaining `coefficient_bits`.
    pub worst_row: String,
    /// Maximum bit width among finite row sides within `2^53`.
    pub side_bits: u64,
    /// Count of finite row sides exceeding `2^53`.
    pub checked_sides: u64,
    /// Count of finite column bounds exceeding `2^53`.
    pub checked_bounds: u64,
    /// Maximum bit width among coprime row activity reaches.
    pub activity_bits: u64,
    /// Maximum bit width among coprime objective scale numerator/denominator.
    pub sigma_bits: u64,
    /// Maximum bit width among coprime integer objective costs.
    pub cost_bits: u64,
    /// Bit width of the coprime objective activity reach.
    pub objective_bits: u64,
    /// Count of costed columns lacking finite bounds within `2^53`.
    pub objective_free: u64,
    /// Whether the objective constant is integral on the coprime costs.
    pub offset_whole: Whole,
    /// Total fractional integer-column bounds rounded inward.
    pub rounded: u64,
    /// Total integer columns emptied by inward rounding.
    pub emptied: u64,
    /// Short tags for any representability threshold exceeded (`coef`, `activity`, `cost`, `objactivity`).
    pub reasons: Vec<&'static str>,
}

impl Report {
    /// Summarizes scaling metrics across `read`, `columns`, `rows`, and `objective`.
    pub fn of(
        read: &mps::Mps,
        columns: &[factors::Column],
        rows: &[factors::Row],
        objective: &factors::Objective,
    ) -> Report {
        let bits = |value: &BigRational| value.numer().bits().max(value.denom().bits());
        let limit = BigInt::from(1_i64 << unrepresentable::Unrepresentable::SIDE);
        let coefficient = BigInt::from(1_i64 << unrepresentable::Unrepresentable::COEFFICIENT);
        let activity = BigInt::one() << 127_u32;
        let worst = rows
            .iter()
            .fold(None::<&factors::Row>, |worst, row| match worst {
                Some(worst) if worst.coefficient() >= row.coefficient() => Some(worst),
                _ => Some(row),
            })
            .filter(|row| !row.coefficient().is_zero());
        let largest_coefficient = worst.map_or_else(BigInt::zero, |row| row.coefficient().clone());
        let largest_activity = rows
            .iter()
            .map(factors::Row::activity)
            .max()
            .cloned()
            .unwrap_or_default();
        let reasons = [
            (largest_coefficient > coefficient, "coef"),
            (largest_activity > activity, "activity"),
            (*objective.cost() > coefficient, "cost"),
            (*objective.activity() > activity, "objactivity"),
        ]
        .into_iter()
        .filter_map(|(failed, reason)| failed.then_some(reason))
        .collect();
        let scaled: Vec<&factors::Column> = columns
            .iter()
            .filter(|column| !column.scale().is_one())
            .collect();

        Report {
            columns_scaled: scaled.len() as u64,
            column_bits: scaled
                .iter()
                .map(|column| column.scale().bits())
                .max()
                .unwrap_or(0),
            rows_scaled: rows.iter().filter(|row| !row.multiple().is_one()).count() as u64,
            row_bits: rows
                .iter()
                .filter(|row| !row.multiple().is_one())
                .map(|row| row.multiple().bits())
                .max()
                .unwrap_or(0),
            net_bits: rows.iter().map(|row| bits(row.least())).max().unwrap_or(0),
            coefficient_bits: largest_coefficient.bits(),
            worst_row: worst
                .and_then(|row| read.rows().get(row.index()))
                .map_or_else(String::new, |listed| listed.name.clone()),
            side_bits: rows
                .iter()
                .flat_map(factors::Row::sides)
                .filter(|side| **side <= limit)
                .map(BigInt::bits)
                .max()
                .unwrap_or(0),
            checked_sides: rows
                .iter()
                .flat_map(factors::Row::sides)
                .filter(|side| **side > limit)
                .count() as u64,
            checked_bounds: columns.iter().map(factors::Column::checked).sum(),
            activity_bits: largest_activity.bits(),
            sigma_bits: bits(objective.least()),
            cost_bits: objective.cost().bits(),
            objective_bits: objective.activity().bits(),
            objective_free: objective.free(),
            offset_whole: match objective.constant().is_integer() {
                true => Whole::Whole,
                false => Whole::Fractional,
            },
            rounded: columns.iter().map(factors::Column::rounded).sum(),
            emptied: columns.iter().filter(|column| column.emptied()).count() as u64,
            reasons,
        }
    }
}

/// Integrality classification of the scaled objective constant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Whole {
    /// Constant is an exact integer under the coprime objective scale.
    #[default]
    Whole,
    /// Constant remains fractional under the coprime objective scale.
    Fractional,
}
