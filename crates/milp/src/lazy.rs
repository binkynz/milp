//! Lazy constraint callbacks, separation capabilities, column locks, exact cuts, and
//! integral/relaxed point views.
//!
//! A [`LazyFamily`] represents constraints that are too numerous or implicit to state up front.
//! During search, the solver invokes [`LazyFamily::check`] on integral candidates (and
//! [`LazyFamily::separate`] on fractional relaxation points when [`LazyFamily::capabilities`]
//! returns [`Capabilities::Fractional`]).
//!
//! Every returned [`LazyCut`] is validated at runtime: empty cuts, variables outside
//! `support() ∪ owned()`, arithmetic overflow, or cuts returned by `check` that are not violated
//! by the candidate point abort the solve fail-closed with [`crate::solve::SolveError::InvalidLazyCut`].

use crate::{exact, model};

/// Separation capability declared by a [`LazyFamily`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Capabilities {
    /// Family checks and separates only at integral assignments (default).
    #[default]
    IntegralOnly,
    /// Family also separates globally valid linear cuts at fractional LP relaxation points.
    Fractional,
}

/// Conservative downward and upward variable lock counts reported by [`LazyFamily::locks`].
///
/// Reporting `None` disables dual presolve reductions on that variable; reporting
/// `Some(Locks::NONE)` informs presolve that the variable is unconstrained by this family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Locks {
    down: u32,
    up: u32,
}

impl Locks {
    /// Zero locks (`down = 0, up = 0`), allowing unrestricted dual reductions.
    pub const NONE: Self = Self { down: 0, up: 0 };

    /// Constructs lock counts `(down, up)`.
    #[must_use]
    pub const fn new(down: u32, up: u32) -> Self {
        Self { down, up }
    }

    /// Number of implicit constraints potentially violated by decreasing the variable.
    #[must_use]
    pub const fn down(self) -> u32 {
        self.down
    }

    /// Number of implicit constraints potentially violated by increasing the variable.
    #[must_use]
    pub const fn up(self) -> u32 {
        self.up
    }
}

/// Read-only integral variable assignment handed to [`LazyFamily`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point {
    values: Vec<i64>,
}

impl Point {
    pub(crate) fn from_raw(values: Vec<i64>) -> Self {
        Self { values }
    }

    pub(crate) fn as_raw(&self) -> &[i64] {
        &self.values
    }

    /// Returns the integer value assigned to `var`, or `None` if `var` is unknown.
    pub fn int_value(&self, var: model::Var) -> Option<i64> {
        self.values.get(var.index()).copied()
    }

    /// Iterates over all `(Var, i64)` assignments in canonical variable order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, i64)> + '_ {
        self.values.iter().enumerate().filter_map(|(slot, &val)| {
            u32::try_from(slot)
                .ok()
                .map(|s| (model::Var::from_slot(s), val))
        })
    }

    /// Builds a new whole `Point` with updated values for the specified variables.
    ///
    /// Returns `None` if any `Var` is out of range for this model.
    #[must_use]
    pub fn with_values(
        &self,
        updates: impl IntoIterator<Item = (model::Var, i64)>,
    ) -> Option<Self> {
        let mut next = self.values.clone();
        for (var, val) in updates {
            let slot = next.get_mut(var.index())?;
            *slot = val;
        }

        Some(Self { values: next })
    }
}

/// Read-only fractional LP relaxation point handed to [`LazyFamily::separate`].
#[derive(Clone, Debug)]
pub struct RelaxedPoint {
    values: Vec<f64>,
}

impl RelaxedPoint {
    pub(crate) fn from_raw(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// Returns the LP relaxation value of `var`, or `None` if `var` is unknown.
    pub fn value(&self, var: model::Var) -> Option<f64> {
        self.values.get(var.index()).copied()
    }

    /// Iterates over all `(Var, f64)` relaxation values in canonical variable order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, f64)> + '_ {
        self.values.iter().enumerate().filter_map(|(slot, &val)| {
            u32::try_from(slot)
                .ok()
                .map(|s| (model::Var::from_slot(s), val))
        })
    }
}

/// Outcome of fast in-place owned-variable evaluation in [`LazyFamily::evaluate_owned`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LazyEvaluated {
    /// All `owned()` variable values were written into `owned_out`.
    Evaluated,
    /// The given `support()` assignment is infeasible under this family.
    Infeasible,
    /// This family does not implement in-place evaluation; fall back to `complete()`.
    Unsupported,
}

/// Exact linear cut returned by a [`LazyFamily`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LazyCut {
    terms: Vec<(model::Var, i64)>,
    range: model::Range,
}

impl LazyCut {
    /// Constructs a cut `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn new(terms: impl IntoIterator<Item = (model::Var, i64)>, range: model::Range) -> Self {
        Self {
            terms: terms.into_iter().collect(),
            range,
        }
    }

    /// Constructs a cut `sum(a_i * x_i) <= rhs`.
    pub fn le(terms: impl IntoIterator<Item = (model::Var, i64)>, rhs: i64) -> Self {
        Self::new(terms, model::Range::at_most(rhs))
    }

    /// Constructs a cut `sum(a_i * x_i) >= rhs`.
    pub fn ge(terms: impl IntoIterator<Item = (model::Var, i64)>, rhs: i64) -> Self {
        Self::new(terms, model::Range::at_least(rhs))
    }

    /// Constructs a cut `sum(a_i * x_i) == rhs`.
    pub fn eq(terms: impl IntoIterator<Item = (model::Var, i64)>, rhs: i64) -> Self {
        Self::new(terms, model::Range::equal(rhs))
    }

    /// Constructs a ranged cut `lower <= sum(a_i * x_i) <= upper`.
    ///
    /// Fails with [`model::BoundsError::Crossed`] if `lower > upper`.
    pub fn between(
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<Self, model::BoundsError> {
        let range = model::Range::between(lower, upper)?;
        Ok(Self::new(terms, range))
    }

    /// Constructs a cut `sum(a_i * x_i) <= rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]), clearing denominators into minimal coprime
    /// integers.
    pub fn try_le<T: exact::Scalar>(
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<Self, exact::ScalingError> {
        Self::try_scalar_row(terms, None, Some(rhs))
    }

    /// Constructs a cut `sum(a_i * x_i) >= rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]), clearing denominators into minimal coprime
    /// integers.
    pub fn try_ge<T: exact::Scalar>(
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<Self, exact::ScalingError> {
        Self::try_scalar_row(terms, Some(rhs), None)
    }

    /// Constructs a cut `sum(a_i * x_i) == rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]), clearing denominators into minimal coprime
    /// integers.
    pub fn try_eq<T: exact::Scalar>(
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<Self, exact::ScalingError> {
        Self::try_scalar_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Constructs a ranged cut `lower <= sum(a_i * x_i) <= upper` over any [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]), clearing denominators into minimal
    /// coprime integers.
    ///
    /// Fails with [`exact::ScalingError::CrossedRange`] if `lower > upper`.
    pub fn try_between<T: exact::Scalar>(
        terms: impl IntoIterator<Item = (model::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<Self, exact::ScalingError> {
        Self::try_scalar_row(terms, Some(lower), Some(upper))
    }

    fn try_scalar_row<T: exact::Scalar>(
        terms: impl IntoIterator<Item = (model::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<Self, exact::ScalingError> {
        match exact::collect_scalar_row(terms, lower, upper) {
            exact::ScalarRow::Int {
                terms,
                lower,
                upper,
            } => {
                let range = match (lower, upper) {
                    (Some(lo), Some(hi)) => model::Range::between(lo, hi)
                        .map_err(|_| exact::ScalingError::CrossedRange)?,
                    (Some(lo), None) => model::Range::at_least(lo),
                    (None, Some(hi)) => model::Range::at_most(hi),
                    (None, None) => return Err(exact::ScalingError::CrossedRange),
                };

                Ok(Self::new(terms, range))
            }
            exact::ScalarRow::Rational {
                terms,
                lower,
                upper,
            } => {
                let scaled = exact::scale_rational_row(terms, lower, upper)?;
                let range = match (scaled.lower, scaled.upper) {
                    (Some(lo), Some(hi)) => model::Range::between(lo, hi)
                        .map_err(|_| exact::ScalingError::CrossedRange)?,
                    (Some(lo), None) => model::Range::at_least(lo),
                    (None, Some(hi)) => model::Range::at_most(hi),
                    (None, None) => return Err(exact::ScalingError::CrossedRange),
                };

                Ok(Self::new(scaled.terms, range))
            }
        }
    }

    /// Returns the raw linear terms of this cut.
    pub fn terms(&self) -> &[(model::Var, i64)] {
        &self.terms
    }

    /// Returns the exact valid range of this cut.
    pub const fn range(&self) -> model::Range {
        self.range
    }
}

/// Result of [`LazyFamily::check`] on an integral candidate point.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LazyVerdict {
    /// The candidate satisfies every constraint of this family.
    Accept,
    /// The candidate violates this family; every returned cut must be violated by the candidate
    /// and satisfied by every truly feasible point.
    Reject(Vec<LazyCut>),
}

/// Exact, deterministic lazy constraint callback.
///
/// # Contract
///
/// - Every variable in `support()` and `owned()` must be `VarKind::Integer` (validated at
///   [`model::Builder::build`]). `support()` and `owned()` must be disjoint.
/// - `check` must be deterministic and exact on integral points. Every cut returned in
///   [`LazyVerdict::Reject`] must be non-empty, reference only `support() ∪ owned()`, be violated
///   by `point`, and hold for every feasible solution.
/// - `evaluate_owned` receives `support_vals` in the exact order of `support()` and an `owned_out`
///   slice whose length equals `owned().len()`.
pub trait LazyFamily: Send + Sync {
    /// Declares whether this family supports fractional LP separation ([`Capabilities::Fractional`])
    /// or integral-only checks ([`Capabilities::IntegralOnly`]).
    fn capabilities(&self) -> Capabilities {
        Capabilities::IntegralOnly
    }

    /// Variables read by this family (all must be integer).
    fn support(&self) -> &[model::Var];

    /// Checks whether an integral point satisfies this family, returning violating cuts if not.
    fn check(&self, point: &Point) -> LazyVerdict;

    /// Variables whose values are determined by this family from `support()` (disjoint from `support()`).
    fn owned(&self) -> &[model::Var] {
        &[]
    }

    /// Completes a candidate point by filling in valid values for `owned()` variables, or returns
    /// `None` if no valid completion exists.
    fn complete(&self, _point: &Point) -> Option<Point> {
        None
    }

    /// Fast, allocation-free evaluation of `owned()` variables from `support()` values in
    /// `support()` order. The solver guarantees `support_vals.len() == self.support().len()` and
    /// `owned_out.len() == self.owned().len()`.
    fn evaluate_owned(&self, _support_vals: &[i64], _owned_out: &mut [i64]) -> LazyEvaluated {
        LazyEvaluated::Unsupported
    }

    /// Optionally separates cuts from a fractional LP relaxation point when [`Self::capabilities`]
    /// returns [`Capabilities::Fractional`].
    fn separate(&self, _point: &RelaxedPoint, _out: &mut Vec<LazyCut>) {}

    /// Conservative lock counts for `var` when `var` belongs to `support() ∪ owned()`.
    ///
    /// Returning `None` (the default) disables dual presolve reductions on `var`. Variables outside
    /// `support() ∪ owned()` are automatically treated as unlocked (`Some(Locks::NONE)`).
    fn locks(&self, _var: model::Var) -> Option<Locks> {
        None
    }
}
