//! Opt-in row-relative decimal snapping for floating-point-printed MPS files.
//!
//! Snaps each constraint row and the primary objective onto a single power-of-ten quantum derived
//! from its largest coefficient (`10^(E - k + 1)` for `k` significant digits), rounding half to
//! even and dropping magnitudes below `10^-9`. Results are exact for the snapped MPS model only.

use std::cmp::Ordering;
use std::str::FromStr as _;

use num_bigint::BigInt;
use num_integer::Integer as _;
use num_traits::{Signed as _, Zero as _};

use milp_exact::decimal;

use crate::mps;

/// An MPS model snapped row-by-row to `digits` significant digits, with per-row and per-column
/// change tallies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapping {
    digits: Digits,
    mps: mps::Mps,
    rows: Vec<Row>,
    columns: Vec<Column>,
}

impl Snapping {
    /// Applies row-relative decimal snapping with `digits` significant digits to `read`.
    pub fn of(read: &mps::Mps, digits: Digits) -> Result<Snapping, mps::Error> {
        let rule = Rule::new(digits);
        let places = Snapping::places(read, digits);
        let objective = read.objective();
        let at = |row: usize| places.get(row).copied().unwrap_or(Place::Read);
        let side = |row: usize| match Some(row) == objective {
            true => Place::Own,
            false => at(row),
        };
        let range = |row: usize| match read.rows().get(row).map(|row| row.kind) {
            Some(mps::Kind::Free) | None => Place::Read,
            Some(_) => at(row),
        };
        let snapped = |entries: &[mps::Entry], place: &dyn Fn(usize) -> Place| {
            entries
                .iter()
                .map(|entry| {
                    Ok(mps::Entry {
                        row: entry.row,
                        value: place(entry.row).snapped(&rule, &entry.value)?,
                    })
                })
                .collect::<Result<Vec<mps::Entry>, mps::Error>>()
        };

        let columns = read
            .columns()
            .iter()
            .map(|column| {
                Ok(mps::Column {
                    name: column.name.clone(),
                    kind: column.kind,
                    entries: snapped(&column.entries, &at)?,
                })
            })
            .collect::<Result<Vec<mps::Column>, mps::Error>>()?;
        let rhs = snapped(read.rhs(), &side)?;
        let ranges = snapped(read.ranges(), &range)?;
        let bounds = read
            .bounds()
            .iter()
            .map(|line| {
                Ok(mps::Bound {
                    column: line.column,
                    kind: line.kind,
                    value: line
                        .value
                        .as_ref()
                        .map(|value| rule.own(value))
                        .transpose()?,
                })
            })
            .collect::<Result<Vec<mps::Bound>, mps::Error>>()?;

        let by_row = Snapping::tallied(
            read.rows().len(),
            read.columns()
                .iter()
                .zip(&columns)
                .flat_map(|(before, after)| before.entries.iter().zip(&after.entries))
                .chain(read.rhs().iter().zip(&rhs))
                .chain(read.ranges().iter().zip(&ranges))
                .map(|(before, after)| (before.row, &before.value, &after.value)),
        );
        let by_column = Snapping::tallied(
            read.columns().len(),
            read.bounds()
                .iter()
                .zip(&bounds)
                .filter_map(|(before, after)| {
                    Some((before.column, before.value.as_ref()?, after.value.as_ref()?))
                }),
        );
        let rows = read
            .rows()
            .iter()
            .zip(by_row)
            .enumerate()
            .map(|(index, (row, (changed, dropped)))| Row {
                name: row.name.clone(),
                quantum: at(index).quantum(),
                changed,
                dropped,
            })
            .collect();
        let columns_moved = read
            .columns()
            .iter()
            .zip(by_column)
            .map(|(column, (changed, dropped))| Column {
                name: column.name.clone(),
                changed,
                dropped,
            })
            .collect();
        let columns = columns
            .into_iter()
            .map(|column| mps::Column {
                entries: column
                    .entries
                    .into_iter()
                    .filter(|entry| !entry.value.is_zero())
                    .collect(),
                ..column
            })
            .collect();
        let sections = mps::Sections::new(read.rows().to_vec(), columns, rhs, ranges, bounds);

        Ok(Snapping {
            digits,
            mps: mps::Mps::new(read.name().to_owned(), read.sense(), sections)
                .with_infinity(read.infinity().clone()),
            rows,
            columns: columns_moved,
        })
    }

    /// Significant digits kept by this snapping pass.
    pub fn digits(&self) -> Digits {
        self.digits
    }

    /// Resulting snapped MPS model.
    pub fn mps(&self) -> &mps::Mps {
        &self.mps
    }

    /// Per-row snapping statistics in file order.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Per-column bound snapping statistics in file order.
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    fn places(read: &mps::Mps, digits: Digits) -> Vec<Place> {
        let orders = read
            .columns()
            .iter()
            .flat_map(|column| &column.entries)
            .filter_map(|entry| Some((entry.row, Quantum::order(&entry.value)?)))
            .fold(vec![None; read.rows().len()], |mut orders, (row, order)| {
                if let Some(largest) = orders.get_mut(row) {
                    *largest = Some(largest.map_or(order, |largest: i64| largest.max(order)));
                }
                orders
            });
        let objective = read.objective();

        read.rows()
            .iter()
            .zip(orders)
            .enumerate()
            .map(
                |(index, (row, order))| match (row.kind, Some(index) == objective, order) {
                    (mps::Kind::Free, false, _) => Place::Read,
                    (_, _, Some(order)) => Place::On(Quantum::under(order, digits)),
                    (_, _, None) => Place::Own,
                },
            )
            .collect()
    }

    fn tallied<'v>(
        places: usize,
        moved: impl Iterator<Item = (usize, &'v decimal::Decimal, &'v decimal::Decimal)>,
    ) -> Vec<(usize, usize)> {
        moved.filter(|(_, before, after)| before != after).fold(
            vec![(0, 0); places],
            |mut tally, (place, _, after)| {
                if let Some((changed, dropped)) = tally.get_mut(place) {
                    *changed += 1;
                    *dropped += usize::from(after.is_zero());
                }
                tally
            },
        )
    }
}

/// Summary of bound values changed and zeroed on one column during snapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    /// Column name.
    pub name: String,
    /// Number of bound entries modified.
    pub changed: usize,
    /// Number of modified bound entries that became zero.
    pub dropped: usize,
}

/// Positive count of significant decimal digits kept during snapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digits(u32);

impl Digits {
    /// Constructs a positive digit count, returning `None` for zero.
    pub fn new(digits: u32) -> Option<Digits> {
        (digits > 0).then_some(Digits(digits))
    }

    /// Returns the raw significant-digit count.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Policy determining how entries of a row are snapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Leave values verbatim as read.
    Read,
    /// Snap each value independently to its own significant digits.
    Own,
    /// Snap values onto a shared row power-of-ten [`Quantum`].
    On(Quantum),
}

impl Place {
    /// Snaps `value` according to this policy and `rule`.
    pub fn snapped(
        self,
        rule: &Rule,
        value: &decimal::Decimal,
    ) -> Result<decimal::Decimal, decimal::Error> {
        match self {
            Place::Read => Ok(value.clone()),
            Place::Own => rule.own(value),
            Place::On(quantum) => rule.on(value, quantum),
        }
    }

    /// Returns the shared quantum if `self` is [`Place::On`].
    pub fn quantum(self) -> Option<Quantum> {
        match self {
            Place::On(quantum) => Some(quantum),
            Place::Read | Place::Own => None,
        }
    }
}

/// Power-of-ten rounding quantum `10^exponent` shared across a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Quantum(i64);

impl Quantum {
    /// Returns the quantum keeping `digits` significant digits below leading order `order`.
    pub fn under(order: i64, digits: Digits) -> Quantum {
        Quantum(
            order
                .saturating_sub(i64::from(digits.get()))
                .saturating_add(1),
        )
    }

    /// Returns `floor(log10 |value|)` from exact decimal digits, or `None` for zero.
    pub fn order(value: &decimal::Decimal) -> Option<i64> {
        if value.is_zero() {
            return None;
        }
        let digits = i64::try_from(value.mantissa().abs().to_string().len()).ok()?;

        Some(
            digits
                .saturating_sub(1)
                .saturating_add(i64::from(value.exponent())),
        )
    }

    /// Returns the base-10 exponent of this quantum.
    pub fn exponent(self) -> i64 {
        self.0
    }

    /// Rounds `value` half to even onto a multiple of `10^self.exponent()`.
    pub fn rounded(self, value: &decimal::Decimal) -> Result<decimal::Decimal, decimal::Error> {
        let places = self.0.saturating_sub(i64::from(value.exponent()));
        if places <= 0 {
            return Ok(value.clone());
        }
        let length = value.mantissa().abs().to_string().len();
        let Some(places) = u32::try_from(places)
            .ok()
            .filter(|&places| usize::try_from(places).is_ok_and(|places| places <= length))
        else {
            return Ok(decimal::Decimal::integer(0));
        };
        let divisor = BigInt::from(10).pow(places);
        let (quotient, remainder) = value.mantissa().div_mod_floor(&divisor);
        let twice: BigInt = remainder * 2;
        let up = match twice.cmp(&divisor) {
            Ordering::Greater => true,
            Ordering::Equal => quotient.is_odd(),
            Ordering::Less => false,
        };
        let multiple = match up {
            true => quotient + 1,
            false => quotient,
        };
        if multiple.is_zero() {
            return Ok(decimal::Decimal::integer(0));
        }

        decimal::Decimal::from_str(&format!("{multiple}e{}", self.0))
    }
}

/// Summary of coefficients, RHS, and ranges modified on one row during snapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Row name.
    pub name: String,
    /// Shared quantum used for this row, if any.
    pub quantum: Option<Quantum>,
    /// Number of values modified.
    pub changed: usize,
    /// Number of modified values dropped to zero.
    pub dropped: usize,
}

/// Scalar snapping rule parameterized by significant-digit count and `10^-9` drop threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    digits: Digits,
}

impl Rule {
    // Values below 10^-9 in magnitude, whose leading digit lies below 10^-9, are dropped.
    const DROPPED: i64 = -10;

    /// Creates a snapping rule keeping `digits` significant digits.
    pub fn new(digits: Digits) -> Rule {
        Rule { digits }
    }

    /// Snaps `value` on its own precision, keeping integers and short decimals unchanged.
    pub fn own(&self, value: &decimal::Decimal) -> Result<decimal::Decimal, decimal::Error> {
        let Some(order) = Quantum::order(value) else {
            return Ok(value.clone());
        };
        if order <= Rule::DROPPED {
            return Ok(decimal::Decimal::integer(0));
        }
        let length = value.mantissa().to_string().trim_start_matches('-').len();
        let short = u32::try_from(length).is_ok_and(|length| length <= self.digits.get());
        if value.exponent() >= 0 || short {
            return Ok(value.clone());
        }

        Quantum::under(order, self.digits).rounded(value)
    }

    /// Snaps `value` onto `quantum`, falling back to [`Rule::own`] if it already lies on it.
    pub fn on(
        &self,
        value: &decimal::Decimal,
        quantum: Quantum,
    ) -> Result<decimal::Decimal, decimal::Error> {
        let rounded = quantum.rounded(value)?;
        if rounded == *value {
            return self.own(value);
        }

        match Quantum::order(&rounded) {
            Some(order) if order <= Rule::DROPPED => Ok(decimal::Decimal::integer(0)),
            _ => Ok(rounded),
        }
    }
}
