//! First-class problem constraints: linear rows, native multi-term indicators, and binary
//! cardinality constraints.
//!
//! # References
//!
//! - P. Bonami, A. Lodi, A. Tramontani, S. Wiese (2015). On mathematical programming with
//!   indicator constraints. Mathematical Programming 151(1):191-223.

use crate::problem::{column, objective};
use crate::{domain, index};

/// Binary trigger value activating an [`IndicatorConstraint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActiveOn {
    /// Constraint triggers when `literal == 0`.
    Zero,
    /// Constraint triggers when `literal == 1`.
    One,
}

impl ActiveOn {
    /// Returns `0` for [`ActiveOn::Zero`] or `1` for [`ActiveOn::One`].
    pub const fn value(self) -> i64 {
        match self {
            ActiveOn::Zero => 0,
            ActiveOn::One => 1,
        }
    }

    /// Returns the opposite trigger polarity.
    pub const fn other(self) -> ActiveOn {
        match self {
            ActiveOn::Zero => ActiveOn::One,
            ActiveOn::One => ActiveOn::Zero,
        }
    }

    /// Returns `true` when `value == self.value()`.
    pub const fn matches_i64(self, value: i64) -> bool {
        value == self.value()
    }

    /// Returns `"zero"` or `"one"`.
    pub const fn name(self) -> &'static str {
        match self {
            ActiveOn::Zero => "zero",
            ActiveOn::One => "one",
        }
    }
}

/// Logical implication direction between an indicator literal and its linear payload.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndicatorMode {
    /// One-way implication: `(literal == active_on) => (a^T x in range)`.
    If,
    /// Reverse implication: `(a^T x in range) => (literal == active_on)`.
    OnlyIf,
    /// Equivalence: `(literal == active_on) <=> (a^T x in range)`.
    Iff,
}

impl IndicatorMode {
    /// Returns `true` if `If` direction holds (`If` or `Iff`).
    pub const fn includes_if(self) -> bool {
        matches!(self, IndicatorMode::If | IndicatorMode::Iff)
    }

    /// Returns `true` if `OnlyIf` direction holds (`OnlyIf` or `Iff`).
    pub const fn includes_only_if(self) -> bool {
        matches!(self, IndicatorMode::OnlyIf | IndicatorMode::Iff)
    }
}

/// Relational sense of a binary [`CardinalityConstraint`] `sum u_s ~ k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardinalitySense {
    /// At most `k` binaries active: `sum u_s <= k`.
    AtMost,
    /// At least `k` binaries active: `sum u_s >= k`.
    AtLeast,
    /// Exactly `k` binaries active: `sum u_s == k`.
    Equal,
}

impl CardinalitySense {
    /// Converts `(self, rhs)` into the equivalent integer [`domain::Range`].
    pub const fn to_domain_range(self, rhs: u32) -> domain::Range {
        let k = rhs as i64;
        match self {
            CardinalitySense::AtMost => domain::Range::AtMost(k),
            CardinalitySense::AtLeast => domain::Range::AtLeast(k),
            CardinalitySense::Equal => domain::Range::Equal(k),
        }
    }

    /// Returns `"<="`, `">="`, or `"=="`.
    pub const fn symbol(self) -> &'static str {
        match self {
            CardinalitySense::AtMost => "<=",
            CardinalitySense::AtLeast => ">=",
            CardinalitySense::Equal => "==",
        }
    }
}

/// Linear constraint payload `lower <= a^T x <= upper` with canonical sorted non-zero terms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LinearConstraint {
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
}

impl LinearConstraint {
    /// Maximum allowed absolute value (`2^46`) for any coefficient.
    pub const COEFFICIENT_LIMIT: i64 = domain::Coefficient::LIMIT;

    /// Creates a linear constraint from canonical `terms` and `range`.
    pub fn new(terms: Vec<(column::Id, i64)>, range: domain::Range) -> LinearConstraint {
        LinearConstraint { terms, range }
    }

    /// Creates `a^T x >= lower`.
    pub fn at_least(terms: Vec<(column::Id, i64)>, lower: i64) -> LinearConstraint {
        LinearConstraint::new(terms, domain::Range::AtLeast(lower))
    }

    /// Creates `a^T x <= upper`.
    pub fn at_most(terms: Vec<(column::Id, i64)>, upper: i64) -> LinearConstraint {
        LinearConstraint::new(terms, domain::Range::AtMost(upper))
    }

    /// Creates `a^T x = value`.
    pub fn equal(terms: Vec<(column::Id, i64)>, value: i64) -> LinearConstraint {
        LinearConstraint::new(terms, domain::Range::Equal(value))
    }

    /// Creates two-sided `lower <= a^T x <= upper`, returning [`RangeError::Inverted`] if
    /// `lower > upper`.
    pub fn between(
        terms: Vec<(column::Id, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<LinearConstraint, RangeError> {
        let range = domain::Range::between(lower, upper)
            .map_err(|_| RangeError::Inverted { lower, upper })?;

        Ok(LinearConstraint::new(terms, range))
    }

    /// Returns the canonical `(column::Id, coefficient)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the linear activity range.
    pub const fn range(&self) -> domain::Range {
        self.range
    }

    /// Returns `(lower, upper)` activity limits with `None` on any unbounded side.
    pub const fn bounds(&self) -> (Option<i64>, Option<i64>) {
        self.range.bounds()
    }
}

/// First-class indicator constraint `(literal == active_on) <mode> (a^T x in range)` preserving
/// trigger polarity and arbitrary-length linear payloads natively.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndicatorConstraint {
    literal: column::Id,
    active_on: ActiveOn,
    mode: IndicatorMode,
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
}

impl IndicatorConstraint {
    /// Creates an [`IndicatorMode::If`] indicator constraint `(literal == active_on) => (a^T x in range)`.
    pub fn new(
        literal: column::Id,
        active_on: ActiveOn,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
    ) -> IndicatorConstraint {
        IndicatorConstraint {
            literal,
            active_on,
            mode: IndicatorMode::If,
            terms,
            range,
        }
    }

    /// Creates an indicator constraint with explicit [`IndicatorMode`].
    pub fn with_mode(
        literal: column::Id,
        active_on: ActiveOn,
        mode: IndicatorMode,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
    ) -> IndicatorConstraint {
        IndicatorConstraint {
            literal,
            active_on,
            mode,
            terms,
            range,
        }
    }

    /// Returns the binary indicator column.
    pub const fn literal(&self) -> column::Id {
        self.literal
    }

    /// Returns whether the indicator triggers at `0` ([`ActiveOn::Zero`]) or `1` ([`ActiveOn::One`]).
    pub const fn active_on(&self) -> ActiveOn {
        self.active_on
    }

    /// Returns the implication direction ([`IndicatorMode`]).
    pub const fn mode(&self) -> IndicatorMode {
        self.mode
    }

    /// Returns the linear payload `(column::Id, coefficient)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the implied linear activity range.
    pub const fn range(&self) -> domain::Range {
        self.range
    }

    /// Returns `(lower, upper)` limits of the implied linear range.
    pub const fn bounds(&self) -> (Option<i64>, Option<i64>) {
        self.range.bounds()
    }
}

/// First-class binary cardinality constraint `sum_{u in columns} u <= k` / `>= k` / `== k`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CardinalityConstraint {
    columns: Vec<column::Id>,
    sense: CardinalitySense,
    rhs: u32,
}

impl CardinalityConstraint {
    /// Creates a cardinality constraint over `columns` with `sense` and right-hand side `rhs`.
    pub fn new(
        columns: Vec<column::Id>,
        sense: CardinalitySense,
        rhs: u32,
    ) -> CardinalityConstraint {
        CardinalityConstraint {
            columns,
            sense,
            rhs,
        }
    }

    /// Creates `sum u_s <= rhs`.
    pub fn at_most(columns: Vec<column::Id>, rhs: u32) -> CardinalityConstraint {
        CardinalityConstraint::new(columns, CardinalitySense::AtMost, rhs)
    }

    /// Creates `sum u_s >= rhs`.
    pub fn at_least(columns: Vec<column::Id>, rhs: u32) -> CardinalityConstraint {
        CardinalityConstraint::new(columns, CardinalitySense::AtLeast, rhs)
    }

    /// Creates `sum u_s == rhs`.
    pub fn equal(columns: Vec<column::Id>, rhs: u32) -> CardinalityConstraint {
        CardinalityConstraint::new(columns, CardinalitySense::Equal, rhs)
    }

    /// Returns the participating binary columns in canonical order.
    pub fn columns(&self) -> &[column::Id] {
        &self.columns
    }

    /// Returns the cardinality comparison sense.
    pub const fn sense(&self) -> CardinalitySense {
        self.sense
    }

    /// Returns the integer right-hand side `k`.
    pub const fn rhs(&self) -> u32 {
        self.rhs
    }

    /// Returns the equivalent linear activity range.
    pub const fn range(&self) -> domain::Range {
        self.sense.to_domain_range(self.rhs)
    }

    /// Returns the number of binary columns in this cardinality set.
    pub fn len(&self) -> usize {
        self.columns.len()
    }

    /// Returns `true` if no binary columns are listed.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }
}

/// Structural constraint payload inside [`Constraint`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    /// Standard linear constraint `lower <= a^T x <= upper`.
    Linear(LinearConstraint),
    /// Native indicator constraint `(literal == active_on) <mode> (a^T x in range)`.
    Indicator(IndicatorConstraint),
    /// Binary cardinality constraint `sum u_s ~ k`.
    Cardinality(CardinalityConstraint),
}

/// A problem constraint pairing its structural [`ConstraintKind`] with an [`Origin`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Constraint {
    kind: ConstraintKind,
    origin: Origin,
}

impl Constraint {
    /// Creates a constraint from `kind` and `origin`.
    pub fn new(kind: ConstraintKind, origin: Origin) -> Constraint {
        Constraint { kind, origin }
    }

    /// Creates a linear constraint wrapper.
    pub fn linear(linear: LinearConstraint, origin: Origin) -> Constraint {
        Constraint::new(ConstraintKind::Linear(linear), origin)
    }

    /// Creates an indicator constraint wrapper.
    pub fn indicator(indicator: IndicatorConstraint, origin: Origin) -> Constraint {
        Constraint::new(ConstraintKind::Indicator(indicator), origin)
    }

    /// Creates a cardinality constraint wrapper.
    pub fn cardinality(cardinality: CardinalityConstraint, origin: Origin) -> Constraint {
        Constraint::new(ConstraintKind::Cardinality(cardinality), origin)
    }

    /// Returns the structural constraint payload.
    pub const fn kind(&self) -> &ConstraintKind {
        &self.kind
    }

    /// Returns the provenance tag for this constraint.
    pub const fn origin(&self) -> Origin {
        self.origin
    }

    /// Returns the underlying [`LinearConstraint`] if this is [`ConstraintKind::Linear`].
    pub const fn as_linear(&self) -> Option<&LinearConstraint> {
        match &self.kind {
            ConstraintKind::Linear(linear) => Some(linear),
            ConstraintKind::Indicator(_) | ConstraintKind::Cardinality(_) => None,
        }
    }

    /// Returns the underlying [`IndicatorConstraint`] if this is [`ConstraintKind::Indicator`].
    pub const fn as_indicator(&self) -> Option<&IndicatorConstraint> {
        match &self.kind {
            ConstraintKind::Indicator(ind) => Some(ind),
            ConstraintKind::Linear(_) | ConstraintKind::Cardinality(_) => None,
        }
    }

    /// Returns the underlying [`CardinalityConstraint`] if this is
    /// [`ConstraintKind::Cardinality`].
    pub const fn as_cardinality(&self) -> Option<&CardinalityConstraint> {
        match &self.kind {
            ConstraintKind::Cardinality(card) => Some(card),
            ConstraintKind::Linear(_) | ConstraintKind::Indicator(_) => None,
        }
    }
}

/// Dense table of a problem's constraints in canonical [`Id`] order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Constraints {
    items: Vec<Constraint>,
    linear_count: usize,
    indicator_count: usize,
    cardinality_count: usize,
}

impl Constraints {
    /// Builds a constraint table from constraints in insertion order.
    pub fn new(items: Vec<Constraint>) -> Constraints {
        let mut linear_count = 0_usize;
        let mut indicator_count = 0_usize;
        let mut cardinality_count = 0_usize;
        for item in &items {
            match item.kind() {
                ConstraintKind::Linear(_) => linear_count += 1,
                ConstraintKind::Indicator(_) => indicator_count += 1,
                ConstraintKind::Cardinality(_) => cardinality_count += 1,
            }
        }

        Constraints {
            items,
            linear_count,
            indicator_count,
            cardinality_count,
        }
    }

    /// Looks up a constraint by its [`Id`].
    pub fn get(&self, id: Id) -> Option<&Constraint> {
        self.items.get(id.slot())
    }

    /// Iterates over all `(Id, &Constraint)` pairs in canonical insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (Id, &Constraint)> + '_ {
        (0_u32..)
            .zip(&self.items)
            .map(|(slot, item)| (Id::new(slot), item))
    }

    /// Iterates over all linear constraints `(Id, &LinearConstraint)` in insertion order.
    pub fn linear(&self) -> impl Iterator<Item = (Id, &LinearConstraint)> + '_ {
        self.iter()
            .filter_map(|(id, item)| item.as_linear().map(|lin| (id, lin)))
    }

    /// Iterates over all indicator constraints `(Id, &IndicatorConstraint)` in insertion order.
    pub fn indicators(&self) -> impl Iterator<Item = (Id, &IndicatorConstraint)> + '_ {
        self.iter()
            .filter_map(|(id, item)| item.as_indicator().map(|ind| (id, ind)))
    }

    /// Iterates over all cardinality constraints `(Id, &CardinalityConstraint)` in insertion order.
    pub fn cardinalities(&self) -> impl Iterator<Item = (Id, &CardinalityConstraint)> + '_ {
        self.iter()
            .filter_map(|(id, item)| item.as_cardinality().map(|card| (id, card)))
    }

    /// Returns total number of constraints across all kinds.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no constraints exist.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the number of linear constraints.
    pub const fn linear_count(&self) -> usize {
        self.linear_count
    }

    /// Returns the number of indicator constraints.
    pub const fn indicator_count(&self) -> usize {
        self.indicator_count
    }

    /// Returns the number of cardinality constraints.
    pub const fn cardinality_count(&self) -> usize {
        self.cardinality_count
    }
}

/// Dense constraint identifier assigned in insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Wraps a zero-based constraint slot index.
    pub const fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the raw `u32` slot index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl index::Key for Id {
    fn slot(self) -> usize {
        Id::slot(self)
    }

    fn from_slot(slot: u32) -> Self {
        Id::new(slot)
    }
}

/// Provenance of a problem constraint: either a caller model constraint or a level-holding row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Constraint lowered from the caller's model with an opaque [`Tag`].
    Model(Tag),
    /// Row encoding the objective of the named lexicographic level for later holds.
    Level(objective::LevelId),
}

/// Opaque caller tag identifying a model constraint; never read by solver decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tag(u32);

impl Tag {
    /// Wraps an opaque `u32` tag value.
    pub const fn new(value: u32) -> Tag {
        Tag(value)
    }

    /// Returns the underlying `u32` tag value.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Canonicalized linear expression: duplicate columns summed in `i128`, zeros dropped, sorted by
/// column [`column::Id`], and checked to fit in `i64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sum {
    terms: Vec<(column::Id, i64)>,
    taken: u64,
}

impl Sum {
    /// Sums `terms` by column in input order, returning `None` if any running sum overflows `i128`
    /// or any non-zero final coefficient exceeds `i64`.
    pub fn new(terms: impl IntoIterator<Item = (column::Id, i128)>) -> Option<Sum> {
        let mut listed: Vec<(column::Id, i128)> = terms.into_iter().collect();
        let taken = u64::try_from(listed.len()).unwrap_or(u64::MAX);
        listed.sort_by_key(|(id, _)| *id);
        let mut summed: Vec<(column::Id, i64)> = Vec::with_capacity(listed.len());
        let mut open: Option<(column::Id, i128)> = None;
        for (id, value) in listed {
            open = match open {
                Some((last, sum)) if last == id => Some((last, sum.checked_add(value)?)),
                Some((last, sum)) => {
                    Sum::close(&mut summed, last, sum)?;
                    Some((id, value))
                }
                None => Some((id, value)),
            };
        }
        if let Some((last, sum)) = open {
            Sum::close(&mut summed, last, sum)?;
        }

        Some(Sum {
            terms: summed,
            taken,
        })
    }

    /// Sums `terms` and additionally checks every non-zero output coefficient fits within
    /// `±domain::COEFFICIENT_LIMIT`.
    pub fn checked_coefficients(
        terms: impl IntoIterator<Item = (column::Id, i128)>,
    ) -> Option<Sum> {
        let sum = Sum::new(terms)?;
        if sum
            .terms
            .iter()
            .all(|&(_, coeff)| domain::Coefficient::admits(i128::from(coeff)))
        {
            Some(sum)
        } else {
            None
        }
    }

    /// Returns the canonicalized `(column::Id, i64)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns how many raw input terms were supplied before summation.
    pub const fn taken(&self) -> u64 {
        self.taken
    }

    /// Consumes this sum and returns the canonicalized terms vector.
    pub fn into_terms(self) -> Vec<(column::Id, i64)> {
        self.terms
    }

    fn close(summed: &mut Vec<(column::Id, i64)>, id: column::Id, sum: i128) -> Option<()> {
        if sum != 0 {
            summed.push((id, i64::try_from(sum).ok()?));
        }

        Some(())
    }
}

/// Errors returned when constructing a two-sided [`LinearConstraint`] range.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RangeError {
    /// The requested lower bound exceeded the upper bound, leaving an empty interval.
    #[error("constraint range lower {lower} is above upper {upper}")]
    Inverted {
        /// The requested inclusive lower bound.
        lower: i64,
        /// The requested inclusive upper bound.
        upper: i64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Activity {
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
}

impl Activity {
    pub(crate) fn of(terms: &[(column::Id, i64)], columns: &[column::Column]) -> Option<Activity> {
        let start = Activity {
            lower: Some(0),
            upper: Some(0),
        };

        terms.iter().try_fold(start, |activity, (id, value)| {
            let listed = columns.get(id.slot())?;
            let at = |side: column::Side| {
                side.finite()
                    .map(|bound| i128::from(*value) * i128::from(bound))
            };
            let (at_lower, at_upper) = (at(listed.lower()), at(listed.upper()));
            let (least, most) = match (*value == 0, at_lower, at_upper) {
                (true, _, _) => (Some(0), Some(0)),
                (false, Some(low), Some(high)) => (Some(low.min(high)), Some(low.max(high))),
                (false, low, high) if *value > 0 => (low, high),
                (false, low, high) => (high, low),
            };
            let add = |sum: Option<i128>, term: Option<i128>| match (sum, term) {
                (Some(sum), Some(term)) => sum.checked_add(term).map(Some),
                _ => Some(None),
            };

            Some(Activity {
                lower: add(activity.lower, least)?,
                upper: add(activity.upper, most)?,
            })
        })
    }

    pub(crate) fn of_cardinality(
        columns_ids: &[column::Id],
        columns: &[column::Column],
    ) -> Option<Activity> {
        let mut lo = 0_i128;
        let mut hi = 0_i128;
        for &id in columns_ids {
            let col = columns.get(id.slot())?;
            let bounds = col.finite()?;
            lo = lo.checked_add(i128::from(bounds.lower()))?;
            hi = hi.checked_add(i128::from(bounds.upper()))?;
        }

        Some(Activity {
            lower: Some(lo),
            upper: Some(hi),
        })
    }

    pub(crate) fn meets(self, range: domain::Range) -> bool {
        let (lower, upper) = match range {
            domain::Range::Equal(value) => (Some(i128::from(value)), Some(i128::from(value))),
            domain::Range::AtLeast(value) => (Some(i128::from(value)), self.upper),
            domain::Range::AtMost(value) => (self.lower, Some(i128::from(value))),
            domain::Range::Between(between) => (
                Some(i128::from(between.lower())),
                Some(i128::from(between.upper())),
            ),
        };
        let lower = match (lower, self.lower) {
            (Some(range), Some(activity)) => Some(range.max(activity)),
            (one, other) => one.or(other),
        };
        let upper = match (upper, self.upper) {
            (Some(range), Some(activity)) => Some(range.min(activity)),
            (one, other) => one.or(other),
        };

        match (lower, upper) {
            (Some(lower), Some(upper)) => lower <= upper,
            _ => true,
        }
    }
}
