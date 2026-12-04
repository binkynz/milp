//! Exact MPS entry pipeline: free-side boxing, rational scaling, row snapping, and rescaling maps.
//!
//! Transforms a parsed [`crate::mps::Mps`] into a scaled integer [`crate::instance::Instance`]
//! without floating-point rounding, preserving exact column/objective rescaling factors and
//! proof-replayable free-side boxing derivations.

pub mod activity {
    //! Exact activity-range verification over finite and free column boxes.
    //!
    //! Mirrors the LP engine's clipping rule to identify the first row or objective whose real
    //! (non-steering) activity exceeds `2^53` before constructing a solver model.

    use crate::entry::{BOUND_LIMIT, ColumnSide, unrepresentable};
    use crate::instance;

    /// Activity-range analyzer for a scaled [`instance::Instance`] paired with column finiteness.
    #[derive(Clone, Copy, Debug)]
    pub struct Activity<'i> {
        instance: &'i instance::Instance,
        sides: &'i [(ColumnSide, ColumnSide)],
    }

    impl<'i> Activity<'i> {
        /// Creates an activity analyzer for `instance` and per-column `(lower, upper)` finiteness.
        pub fn new(
            instance: &'i instance::Instance,
            sides: &'i [(ColumnSide, ColumnSide)],
        ) -> Activity<'i> {
            Activity { instance, sides }
        }

        /// Returns the first row or objective activity exceeding `2^53` (rows in file order before
        /// the primary objective), or `None` if every real activity fits.
        pub fn unrepresentable(&self) -> Option<unrepresentable::Unrepresentable> {
            let limit = unrepresentable::Unrepresentable::SIDE;
            let row = self.instance.rows.iter().find_map(|row| {
                let (lower, upper) = self.range(&row.terms);
                let (own_lower, own_upper) = match row.range {
                    instance::Range::Equal(value) => (Some(value), Some(value)),
                    instance::Range::AtLeast(value) => (Some(value), None),
                    instance::Range::AtMost(value) => (None, Some(value)),
                    instance::Range::Between { lower, upper } => (Some(lower), Some(upper)),
                };
                let clipped = |own: Option<i64>, side: Reach, tighter: fn(i128, i128) -> i128| {
                    let own = own.map(i128::from);
                    match (own, side) {
                        (Some(own), Reach::Real(side)) => Reach::Real(tighter(own, side)),
                        (Some(own), Reach::Steering(side)) if tighter(own, side) == own => {
                            Reach::Real(own)
                        }
                        (Some(_) | None, side) => side,
                    }
                };
                let lower = clipped(own_lower, lower, i128::max);
                let upper = clipped(own_upper, upper, i128::min);
                Activity::beyond(lower)
                    .or_else(|| Activity::beyond(upper))
                    .map(|side| unrepresentable::Unrepresentable::Activity {
                        row: row.name.clone(),
                        bits: Activity::bits(side),
                        limit,
                    })
            });
            if row.is_some() {
                return row;
            }

            let objective = self.instance.objectives.first()?;
            let (lower, upper) = self.range(&objective.terms);
            Activity::beyond(lower)
                .or_else(|| Activity::beyond(upper))
                .map(|side| unrepresentable::Unrepresentable::Objective {
                    bits: Activity::bits(side),
                    limit,
                })
        }

        fn range(&self, terms: &[instance::Term]) -> (Reach, Reach) {
            let (mut lower, mut upper) = ((0_i128, false), (0_i128, false));
            for term in terms.iter().filter(|term| term.value != 0) {
                let slot = usize::try_from(term.column).ok();
                let Some(column) = slot.and_then(|slot| self.instance.columns.get(slot)) else {
                    continue;
                };
                let (free_lower, free_upper) = slot
                    .and_then(|slot| self.sides.get(slot))
                    .map_or((false, false), |(lower, upper)| {
                        (lower.is_free(), upper.is_free())
                    });
                let a = i128::from(term.value);
                let (at_lower, at_upper) =
                    (a * i128::from(column.lower), a * i128::from(column.upper));
                let (from_lower, from_upper) = match term.value < 0 {
                    true => (free_upper, free_lower),
                    false => (free_lower, free_upper),
                };
                lower = (
                    lower.0.saturating_add(at_lower.min(at_upper)),
                    lower.1 || from_lower,
                );
                upper = (
                    upper.0.saturating_add(at_lower.max(at_upper)),
                    upper.1 || from_upper,
                );
            }
            let side = |(value, steering): (i128, bool)| match steering {
                true => Reach::Steering(value),
                false => Reach::Real(value),
            };

            (side(lower), side(upper))
        }

        fn beyond(side: Reach) -> Option<i128> {
            match side {
                Reach::Real(value) if value.unsigned_abs() > BOUND_LIMIT.unsigned_abs().into() => {
                    Some(value)
                }
                Reach::Real(_) | Reach::Steering(_) => None,
            }
        }

        fn bits(value: i128) -> u64 {
            u64::from(128 - value.unsigned_abs().leading_zeros())
        }
    }

    /// One side of a linear expression's activity range over column boxes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Reach {
        /// Exact activity bound determined entirely by finite column bounds.
        Real(i128),
        /// Steering-only activity bound to which at least one free column side contributes.
        Steering(i128),
    }
}
pub mod boxing;
pub mod scaled;
pub mod scaling;
pub mod snapping;
pub mod unrepresentable {
    //! Exact diagnostics explaining why a scaled MPS model exceeds fixed-width integer bounds.
    //!
    //! Reports the exact element (coefficient, cost, row side, column bound, objective constant, or
    //! row/objective activity), its required bit width, the engine limit in bits, and the scaling
    //! source that caused it to exceed representable range.

    use std::fmt;

    use num_rational::BigRational;
    use thiserror::Error;

    /// Exact reason why a scaled MPS value or activity lies beyond exact `i64` solver limits.
    #[derive(Clone, Debug, PartialEq, Eq, Error)]
    pub enum Unrepresentable {
        /// A constraint coefficient exceeds `2^COEFFICIENT` after scaling.
        #[error(
            "row {row}, column {column}: a coefficient of {bits} bits, past 2^{limit}, under {scale}"
        )]
        Coefficient {
            /// Name of the constraint row.
            row: String,
            /// Name of the column.
            column: String,
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`COEFFICIENT`).
            limit: u64,
            /// Scale that produced the overflow.
            scale: Scale,
        },
        /// An objective cost exceeds `2^COEFFICIENT` after scaling.
        #[error("column {column}: a cost of {bits} bits, past 2^{limit}, under {scale}")]
        Cost {
            /// Name of the column.
            column: String,
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`COEFFICIENT`).
            limit: u64,
            /// Scale that produced the overflow.
            scale: Scale,
        },
        /// A row right-hand side exceeds `2^SIDE` (when scaled) or `i64`.
        #[error("row {row}: a side of {bits} bits, past 2^{limit}, under {scale}")]
        Side {
            /// Name of the constraint row.
            row: String,
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`SIDE`).
            limit: u64,
            /// Scale that produced the overflow.
            scale: Scale,
        },
        /// A column bound exceeds `2^SIDE` (when scaled) or `i64`.
        #[error("column {column}: a bound of {bits} bits, past 2^{limit}, under {scale}")]
        Bound {
            /// Name of the column.
            column: String,
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`SIDE`).
            limit: u64,
            /// Scale that produced the overflow.
            scale: Scale,
        },
        /// Objective constant is fractional or exceeds `i128` under the objective scale.
        #[error("the objective's constant is not a whole number of {bits} bits under its scale")]
        Offset {
            /// Largest bit width of the scaled constant's numerator or denominator.
            bits: u64,
        },
        /// Real objective activity over finite column boxes exceeds `2^SIDE`.
        #[error("the objective's activity: a side of {bits} bits, past 2^{limit}")]
        Objective {
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`SIDE`).
            limit: u64,
        },
        /// Real row activity over finite column boxes exceeds `2^SIDE`.
        #[error("row {row}: an activity side of {bits} bits, past 2^{limit}")]
        Activity {
            /// Name of the constraint row.
            row: String,
            /// Required magnitude bit width.
            bits: u64,
            /// Bit-width limit (`SIDE`).
            limit: u64,
        },
    }

    impl Unrepresentable {
        /// Maximum coefficient or objective cost magnitude in bits (`2^40`).
        pub const COEFFICIENT: u64 = 40;
        /// Maximum bound, row side, or activity magnitude in bits (`2^53`).
        pub const SIDE: u64 = 53;

        /// Returns a short diagnostic category name for this refusal reason.
        pub fn name(&self) -> &'static str {
            match self {
                Unrepresentable::Coefficient { .. } => "coefficient",
                Unrepresentable::Cost { .. } => "cost",
                Unrepresentable::Side { .. } => "side",
                Unrepresentable::Bound { .. } => "bound",
                Unrepresentable::Offset { .. } => "offset",
                Unrepresentable::Objective { .. } => "objective",
                Unrepresentable::Activity { .. } => "activity",
            }
        }
    }

    /// Summary of the rational scale factor that caused a value to exceed representable bounds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Scale {
        bits: u64,
        source: Source,
    }

    impl Scale {
        /// Creates a scale summary with `bits` width and originating `source`.
        pub fn new(bits: u64, source: Source) -> Scale {
            Scale { bits, source }
        }

        /// Computes a scale summary from an exact rational factor and its `source`.
        pub fn of(scale: &BigRational, source: Source) -> Scale {
            Scale::new(scale.numer().bits().max(scale.denom().bits()), source)
        }

        /// Maximum bit width of the scale's numerator or denominator.
        pub fn bits(&self) -> u64 {
            self.bits
        }

        /// Origin of the scale factor.
        pub fn source(&self) -> Source {
            self.source
        }
    }

    impl fmt::Display for Scale {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                formatter,
                "the {}'s scale of {} bits",
                self.source, self.bits
            )
        }
    }

    /// Component whose exact scaling factor grew a value beyond solver limits.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Source {
        /// A constraint row's least-common-denominator multiplier.
        Row,
        /// A continuous column's bound-clearing scale.
        Column,
        /// The primary objective's cost-clearing scale.
        Objective,
    }

    impl Source {
        /// Returns the human-readable lowercase name of the scale source.
        pub fn name(self) -> &'static str {
            match self {
                Source::Row => "row",
                Source::Column => "column",
                Source::Objective => "objective",
            }
        }
    }

    impl fmt::Display for Source {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.name())
        }
    }
}

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;
use thiserror::Error;

use crate::mps;

/// Maximum finite column bound magnitude supported by the exact LP engine (`2^53`).
pub const BOUND_LIMIT: i64 = 1_i64 << unrepresentable::Unrepresentable::SIDE;

/// Bound side of a variable (`Lower` or `Upper`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    /// Lower variable bound (`x >= l`).
    Lower,
    /// Upper variable bound (`x <= u`).
    Upper,
}

/// Finiteness and integer value of one side of a scaled column bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnSide {
    /// Finite integer bound in scaled variable units.
    Finite(i64),
    /// Unbounded (free) variable side.
    Free,
}

impl ColumnSide {
    /// Returns `true` if this side is unbounded.
    pub fn is_free(self) -> bool {
        matches!(self, ColumnSide::Free)
    }

    /// Returns the finite integer value, or `None` if free.
    pub fn finite(self) -> Option<i64> {
        match self {
            ColumnSide::Finite(value) => Some(value),
            ColumnSide::Free => None,
        }
    }
}

/// A free column side boxed by exact row-activity propagation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Adopted {
    column: String,
    side: Side,
    value: i64,
    row: String,
}

impl Adopted {
    /// Constructs a record naming the boxed `column`, `side`, integer `value`, and justifying `row`.
    pub fn new(column: String, side: Side, value: i64, row: String) -> Adopted {
        Adopted {
            column,
            side,
            value,
            row,
        }
    }

    /// Name of the boxed column.
    pub fn column(&self) -> &str {
        &self.column
    }

    /// Which side (`Lower` or `Upper`) was boxed.
    pub fn side(&self) -> Side {
        self.side
    }

    /// Exact integer bound value adopted.
    pub fn value(&self) -> i64 {
        self.value
    }

    /// Name of the constraint row whose activity implied this bound.
    pub fn row(&self) -> &str {
        &self.row
    }
}

/// Errors encountered while boxing, scaling, or validating an MPS entry.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying MPS parsing or structural validation failure.
    #[error(transparent)]
    Format(#[from] mps::Error),
    /// A scaled coefficient, bound, side, offset, or activity exceeded exact `i64` limits.
    #[error("a value beyond the engine's reach once scaled: {0}")]
    Unrepresentable(#[from] unrepresentable::Unrepresentable),
    /// Internal invariant failure while converting scaled rationals to integers.
    #[error("internal scaling invariant violation")]
    ScalingInvariant,
}

/// Whether integer variable integrality is preserved or relaxed during boxing and scaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Integrality {
    /// Preserve integer variables (inward rounding of fractional integer bounds).
    Kept,
    /// Relax integer variables to continuous (outward rounding for LP relaxations).
    Relaxed,
}

/// Boxing and scaling artifacts retained alongside a lowered instance for certificate mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    boxing: boxing::Boxing,
    scaling: scaling::Scaling,
}

impl Kept {
    /// Bundles previously derived `boxing` and `scaling`.
    pub fn new(boxing: boxing::Boxing, scaling: scaling::Scaling) -> Kept {
        Kept { boxing, scaling }
    }

    /// Derives both free-side boxing and exact scaling for `read` under `integrality`.
    pub fn of(read: &mps::Mps, integrality: Integrality) -> Result<Kept, Error> {
        let boxing = boxing::Boxing::of(read, integrality)?;
        let boxed = boxing.boxed(read);
        let scaling = scaling::Scaling::of(boxed.as_ref().unwrap_or(read), integrality)?;

        Ok(Kept { boxing, scaling })
    }

    /// Free-side boxing derivations.
    pub fn boxing(&self) -> &boxing::Boxing {
        &self.boxing
    }

    /// Exact column, row, and objective scaling factors.
    pub fn scaling(&self) -> &scaling::Scaling {
        &self.scaling
    }
}

/// Exact inverse mapping from scaled solver units back to original MPS units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rescale {
    columns: Vec<(usize, BigInt)>,
    sigma: BigRational,
    offset: i128,
}

impl Rescale {
    /// Constructs a rescaling map from non-unit `(column_index, scale)` pairs, objective factor
    /// `sigma`, and scaled minimized objective `offset`.
    pub fn new(columns: Vec<(usize, BigInt)>, sigma: BigRational, offset: i128) -> Rescale {
        Rescale {
            columns,
            sigma,
            offset,
        }
    }

    /// Identity rescaling (all scales `1`, offset `0`).
    pub fn identity() -> Rescale {
        Rescale::new(Vec::new(), BigRational::one(), 0)
    }

    /// Returns `true` if no scaling or offset adjustment is present.
    pub fn is_identity(&self) -> bool {
        self.columns.is_empty() && self.sigma.is_one() && self.offset == 0
    }

    /// Non-unit continuous column scales `(column_index, scale)` where `x = x' / scale`.
    pub fn columns(&self) -> &[(usize, BigInt)] {
        &self.columns
    }

    /// Objective scaling factor `sigma`.
    pub fn sigma(&self) -> &BigRational {
        &self.sigma
    }

    /// Scaled minimized objective constant offset.
    pub fn offset(&self) -> i128 {
        self.offset
    }

    /// Maps a scaled primal point back into original MPS column units.
    pub fn values(&self, scaled: &[BigRational]) -> Vec<BigRational> {
        let mut values = scaled.to_vec();
        for (column, scale) in &self.columns {
            if let Some(value) = values.get_mut(*column) {
                *value = &*value / scale;
            }
        }

        values
    }

    /// Maps a scaled minimized objective integer value (including offset) back to original units.
    pub fn value(&self, value: i128) -> BigRational {
        BigRational::from_integer(value.into()) / &self.sigma
    }
}

/// Classification of the primary objective over the model's variable kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// Model has integer variables and the primary objective depends exclusively on integer columns.
    Integer,
    /// Model has integer variables and the primary objective includes at least one continuous column.
    Mixed,
    /// Model has no integer variables (pure LP).
    Linear,
}

impl Shape {
    /// Returns the lowercase diagnostic name (`"integer"`, `"mixed"`, or `"linear"`).
    pub fn name(self) -> &'static str {
        match self {
            Shape::Integer => "integer",
            Shape::Mixed => "mixed",
            Shape::Linear => "linear",
        }
    }
}

/// Reason a model was proven infeasible during entry preparation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Unreachable {
    /// A constraint row cannot be satisfied by any point in its columns' boxes.
    Row(String),
    /// An integer column has no integer inside its rounded lower/upper bounds.
    Column(String),
}

impl Unreachable {
    /// Returns `"row"` or `"column"`.
    pub fn kind(&self) -> &'static str {
        match self {
            Unreachable::Row(_) => "row",
            Unreachable::Column(_) => "column",
        }
    }

    /// Name of the row or column proving infeasibility.
    pub fn name(&self) -> &str {
        match self {
            Unreachable::Row(name) | Unreachable::Column(name) => name,
        }
    }
}
