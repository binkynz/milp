//! Validated integer variable bounds, constraint ranges, and indicator linear inequalities.

use thiserror::Error;

use milp_core::domain;
use milp_core::model::row as core_row;

use crate::{exact, model};

/// Error returned when constructing invalid [`Bounds`] or [`Range`] values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BoundsError {
    /// Lower bound exceeded upper bound.
    #[error("invalid bounds: lower {lower} exceeds upper {upper}")]
    Crossed {
        /// Lower bound.
        lower: i64,
        /// Upper bound.
        upper: i64,
    },
    /// Finite bound exceeded `Bounds::MIN..=Bounds::MAX`.
    #[error("bound {bound} exceeds the exact engine limit")]
    LimitExceeded {
        /// Out-of-range bound value.
        bound: i64,
    },
}

/// Validated finite or half-infinite integer variable bounds (`Bounds::MIN..=Bounds::MAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounds {
    lower: Option<i64>,
    upper: Option<i64>,
}

impl Bounds {
    /// Minimum representable finite variable bound.
    pub const MIN: i64 = -domain::BOUND_LIMIT;
    /// Maximum representable finite variable bound.
    pub const MAX: i64 = domain::BOUND_LIMIT;

    /// Binary variable bounds `[0, 1]`.
    #[must_use]
    pub const fn binary() -> Self {
        Self {
            lower: Some(0),
            upper: Some(1),
        }
    }

    /// Non-negative bounds `[0, +infinity)`.
    #[must_use]
    pub const fn nonnegative() -> Self {
        Self {
            lower: Some(0),
            upper: None,
        }
    }

    /// Unbounded free variable `(-infinity, +infinity)`.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }

    /// Constructs validated bounds from optional lower and upper endpoints.
    ///
    /// Fails if either finite endpoint lies outside `Bounds::MIN..=Bounds::MAX` or if `lower > upper`.
    pub const fn new(lower: Option<i64>, upper: Option<i64>) -> Result<Self, BoundsError> {
        if let Some(lo) = lower
            && (lo < Self::MIN || lo > Self::MAX)
        {
            return Err(BoundsError::LimitExceeded { bound: lo });
        }
        if let Some(hi) = upper
            && (hi < Self::MIN || hi > Self::MAX)
        {
            return Err(BoundsError::LimitExceeded { bound: hi });
        }
        if let (Some(lo), Some(hi)) = (lower, upper)
            && lo > hi
        {
            return Err(BoundsError::Crossed {
                lower: lo,
                upper: hi,
            });
        }

        Ok(Self { lower, upper })
    }

    /// Constructs closed finite bounds `[lower, upper]`.
    pub const fn between(lower: i64, upper: i64) -> Result<Self, BoundsError> {
        Self::new(Some(lower), Some(upper))
    }

    /// Constructs lower-bounded `[lower, +infinity)`.
    pub const fn at_least(lower: i64) -> Result<Self, BoundsError> {
        Self::new(Some(lower), None)
    }

    /// Constructs upper-bounded `(-infinity, upper]`.
    pub const fn at_most(upper: i64) -> Result<Self, BoundsError> {
        Self::new(None, Some(upper))
    }

    /// Constructs fixed bounds `[value, value]`.
    pub const fn fixed(value: i64) -> Result<Self, BoundsError> {
        Self::new(Some(value), Some(value))
    }

    /// Returns the finite lower bound, if any.
    #[must_use]
    pub const fn lower(self) -> Option<i64> {
        self.lower
    }

    /// Returns the finite upper bound, if any.
    #[must_use]
    pub const fn upper(self) -> Option<i64> {
        self.upper
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RangeKind {
    AtMost(i64),
    AtLeast(i64),
    Equal(i64),
    Between { lower: i64, upper: i64 },
}

/// Validated exact integer row range (`lower <= upper`, with at least one finite side).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Range {
    kind: RangeKind,
}

impl Range {
    /// Upper-bounded range `(-infinity, upper]`.
    #[must_use]
    pub const fn at_most(upper: i64) -> Self {
        Self {
            kind: RangeKind::AtMost(upper),
        }
    }

    /// Lower-bounded range `[lower, +infinity)`.
    #[must_use]
    pub const fn at_least(lower: i64) -> Self {
        Self {
            kind: RangeKind::AtLeast(lower),
        }
    }

    /// Equality range `[value, value]`.
    #[must_use]
    pub const fn equal(value: i64) -> Self {
        Self {
            kind: RangeKind::Equal(value),
        }
    }

    /// Two-sided range `[lower, upper]`. Fails with [`BoundsError::Crossed`] if `lower > upper`.
    pub const fn between(lower: i64, upper: i64) -> Result<Self, BoundsError> {
        if lower > upper {
            return Err(BoundsError::Crossed { lower, upper });
        }
        if lower == upper {
            return Ok(Self::equal(lower));
        }

        Ok(Self {
            kind: RangeKind::Between { lower, upper },
        })
    }

    /// Returns the finite lower bound of the range, if any.
    #[must_use]
    pub const fn lower(self) -> Option<i64> {
        match self.kind {
            RangeKind::AtMost(_) => None,
            RangeKind::AtLeast(lo)
            | RangeKind::Equal(lo)
            | RangeKind::Between { lower: lo, .. } => Some(lo),
        }
    }

    /// Returns the finite upper bound of the range, if any.
    #[must_use]
    pub const fn upper(self) -> Option<i64> {
        match self.kind {
            RangeKind::AtLeast(_) => None,
            RangeKind::AtMost(hi) | RangeKind::Equal(hi) | RangeKind::Between { upper: hi, .. } => {
                Some(hi)
            }
        }
    }

    pub(crate) const fn to_domain(self) -> Option<domain::Range> {
        match self.kind {
            RangeKind::AtMost(hi) => Some(domain::Range::AtMost(hi)),
            RangeKind::AtLeast(lo) => Some(domain::Range::AtLeast(lo)),
            RangeKind::Equal(v) => Some(domain::Range::Equal(v)),
            RangeKind::Between { lower, upper } => match domain::Range::between(lower, upper) {
                Ok(r) => Some(r),
                Err(_) => None,
            },
        }
    }
}

/// Linear `<=` inequality handed to [`model::Builder::add_indicator`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LinearLe {
    terms: Vec<(model::Var, i64)>,
    rhs: i64,
}

impl LinearLe {
    /// Constructs a linear `<=` inequality `sum(a_i * x_i) <= rhs`, summing duplicate variables in
    /// exact 128-bit arithmetic.
    ///
    /// Fails with [`model::BuildError::Overflow`] if summed coefficients overflow `i64`.
    pub fn new(
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        rhs: i64,
    ) -> Result<Self, model::BuildError> {
        let summed = core_row::Sum::new(
            terms
                .into_iter()
                .map(|(v, c)| (v.to_column(), i128::from(c))),
        )
        .ok_or(model::BuildError::Overflow)?;
        let collapsed: Vec<(model::Var, i64)> = summed
            .into_terms()
            .into_iter()
            .map(|(id, c)| (model::Var::from_column(id), c))
            .collect();

        Ok(Self {
            terms: collapsed,
            rhs,
        })
    }

    /// Returns the canonical summed `(Var, i64)` terms.
    pub fn terms(&self) -> &[(model::Var, i64)] {
        &self.terms
    }

    /// Returns the right-hand side constant.
    #[must_use]
    pub const fn rhs(&self) -> i64 {
        self.rhs
    }
}

/// Relational constraint kind and right-hand side(s) for decimal or rational indicator constraints.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LinearRange<T> {
    /// Upper-bounded inequality `sum(a_i * x_i) <= rhs`.
    Le(T),
    /// Lower-bounded inequality `sum(a_i * x_i) >= rhs`.
    Ge(T),
    /// Equality constraint `sum(a_i * x_i) == rhs`.
    Eq(T),
    /// Two-sided range `lower <= sum(a_i * x_i) <= upper`.
    Range {
        /// Inclusive lower bound.
        lower: T,
        /// Inclusive upper bound.
        upper: T,
    },
}

impl<T> LinearRange<T> {
    /// Constructs an upper-bounded inequality `sum(a_i * x_i) <= upper`.
    #[must_use]
    pub const fn le(upper: T) -> Self {
        Self::Le(upper)
    }

    /// Constructs a lower-bounded inequality `sum(a_i * x_i) >= lower`.
    #[must_use]
    pub const fn ge(lower: T) -> Self {
        Self::Ge(lower)
    }

    /// Constructs an equality constraint `sum(a_i * x_i) == value`.
    #[must_use]
    pub const fn eq(value: T) -> Self {
        Self::Eq(value)
    }

    /// Constructs a two-sided range `lower <= sum(a_i * x_i) <= upper`, rejecting `lower > upper`
    /// with [`exact::ScalingError::CrossedRange`].
    pub fn between(lower: T, upper: T) -> Result<Self, exact::ScalingError>
    where
        T: PartialOrd,
    {
        if lower > upper {
            return Err(exact::ScalingError::CrossedRange);
        }

        Ok(Self::Range { lower, upper })
    }
}
