//! Deterministic lazy constraint callbacks, separation capabilities, cuts, and point views.
//!
//! Implement [`LazyCallback`] for domain constraints that are impractical to enumerate statically
//! (such as subtour elimination, path connectivity, or scheduling conflicts), and register it via
//! [`model::Model::lazy_callback`].
//!
//! Every [`LazyCut`] emitted by [`LazyCallback::check`] or [`LazyCallback::separate`] is validated:
//! cuts referencing variables outside `support() ∪ owned()`, empty constraints, overflows, or cuts
//! returned from `check` that do not cut off the candidate point fail closed with
//! [`crate::outcome::SolveError::InvalidLazyCut`].

use std::ops::Index;

use crate::model;

/// Separation capability declared by a [`LazyCallback`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Capabilities {
    /// Callback checks and separates at integral candidate points only (default).
    #[default]
    IntegralOnly,
    /// Callback also separates globally valid linear cuts at fractional relaxation points.
    Fractional,
}

/// Conservative downward and upward variable lock counts reported by [`LazyCallback::locks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Locks {
    down: u32,
    up: u32,
}

impl Locks {
    /// Zero locks (`down = 0, up = 0`), allowing full dual presolve reductions.
    pub const NONE: Self = Self { down: 0, up: 0 };

    /// Constructs lock counts `(down, up)`.
    #[must_use]
    pub const fn new(down: u32, up: u32) -> Self {
        Self { down, up }
    }

    /// Conservative lower-bound violation lock count.
    #[must_use]
    pub const fn down(self) -> u32 {
        self.down
    }

    /// Conservative upper-bound violation lock count.
    #[must_use]
    pub const fn up(self) -> u32 {
        self.up
    }
}

/// Read-only integral variable assignment passed to [`LazyCallback::check`] and
/// [`LazyCallback::complete`].
///
/// Unlike [`crate::outcome::Solution::get`] (which returns `Option<&exact::Rational>`), lazy
/// callbacks operate strictly on integral candidate points, so [`Point::get`] returns
/// `Option<i64>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point {
    values: Vec<i64>,
}

impl Point {
    const ZERO: i64 = 0;

    pub(crate) fn from_raw(values: Vec<i64>) -> Self {
        Self { values }
    }

    pub(crate) fn into_raw(self) -> Vec<i64> {
        self.values
    }

    /// Returns the integral value assigned to `var` as `Option<i64>`, or `None` if out of range.
    ///
    /// Note that this returns `Option<i64>` rather than `Option<&exact::Rational>` (compare
    /// [`crate::outcome::Solution::get`]), because lazy callbacks evaluate integral candidates.
    #[must_use]
    pub fn get(&self, var: model::Var) -> Option<i64> {
        self.values.get(var.index()).copied()
    }

    /// Alias for [`Point::get`] returning the integer assignment of `var`.
    #[must_use]
    pub fn int_value(&self, var: model::Var) -> Option<i64> {
        self.get(var)
    }

    /// Returns the dense slice of integer assignments in canonical variable index order.
    #[must_use]
    pub fn values(&self) -> &[i64] {
        &self.values
    }

    /// Iterates over all `(Var, i64)` pairs in canonical variable order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, i64)> + '_ {
        self.values.iter().enumerate().filter_map(|(idx, &val)| {
            u32::try_from(idx)
                .ok()
                .map(|slot| (model::Var::from_slot(slot), val))
        })
    }

    /// Returns a cloned [`Point`] with updated integer assignments for `updates`, or `None` if any
    /// variable lies out of range.
    #[must_use]
    pub fn with_updates(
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

/// Shorthand lookup returning `0` if `var` is out of range. Prefer [`Point::get`] when checking
/// variable membership.
impl Index<model::Var> for Point {
    type Output = i64;

    fn index(&self, var: model::Var) -> &Self::Output {
        self.values.get(var.index()).unwrap_or(&Self::ZERO)
    }
}

/// Steering-only floating-point relaxation point passed to [`LazyCallback::separate`].
#[derive(Clone, Debug, PartialEq)]
pub struct RelaxedPoint {
    values: Vec<f64>,
}

impl RelaxedPoint {
    pub(crate) fn from_raw(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// Returns the floating-point relaxation value of `var` for separation steering only.
    #[must_use]
    pub fn value(&self, var: model::Var) -> Option<f64> {
        self.values.get(var.index()).copied()
    }

    /// Returns the dense slice of relaxation values in canonical variable order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Globally valid linear cutting plane emitted by a [`LazyCallback`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyCut {
    constraint: model::LinearConstraint,
}

impl LazyCut {
    /// Wraps a [`model::LinearConstraint`] as a globally valid lazy cut.
    #[must_use]
    pub fn from_constraint(constraint: model::LinearConstraint) -> Self {
        Self { constraint }
    }

    /// Constructs `lhs <= rhs` as a globally valid lazy cut.
    #[must_use]
    pub fn le(lhs: impl model::IntoLinearExpr, rhs: impl model::IntoRhs) -> Self {
        Self::from_constraint(model::le(lhs, rhs))
    }

    /// Constructs `lhs >= rhs` as a globally valid lazy cut.
    #[must_use]
    pub fn ge(lhs: impl model::IntoLinearExpr, rhs: impl model::IntoRhs) -> Self {
        Self::from_constraint(model::ge(lhs, rhs))
    }

    /// Constructs `lhs == rhs` as a globally valid lazy cut.
    #[must_use]
    pub fn eq(lhs: impl model::IntoLinearExpr, rhs: impl model::IntoRhs) -> Self {
        Self::from_constraint(model::eq(lhs, rhs))
    }

    /// Constructs `lhs in range` (`lo..=hi`, `lo..`, `..=hi`) as a globally valid lazy cut.
    #[must_use]
    pub fn range(lhs: impl model::IntoLinearExpr, bounds: impl model::ConstraintRange) -> Self {
        Self::from_constraint(model::range(lhs, bounds))
    }

    pub(crate) fn into_constraint(self) -> model::LinearConstraint {
        self.constraint
    }
}

impl From<model::LinearConstraint> for LazyCut {
    fn from(constraint: model::LinearConstraint) -> Self {
        Self::from_constraint(constraint)
    }
}

/// Verdict returned by [`LazyCallback::check`] on an integral candidate point.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LazyVerdict {
    /// Candidate satisfies all implicit constraints of this callback.
    Accept,
    /// Candidate violates one or more implicit constraints; return globally valid violating cuts.
    Reject(Vec<LazyCut>),
}

impl LazyVerdict {
    /// Accepts the candidate point.
    #[must_use]
    pub const fn accept() -> Self {
        Self::Accept
    }

    /// Rejects the candidate point with one or more violated global [`LazyCut`]s.
    #[must_use]
    pub fn reject(cuts: impl IntoIterator<Item = LazyCut>) -> Self {
        Self::Reject(cuts.into_iter().collect())
    }
}

/// Deterministic user-supplied lazy constraint separator and feasibility oracle.
pub trait LazyCallback: Send + Sync {
    /// Declares whether separation runs only on integral points or also on fractional relaxations.
    fn capabilities(&self) -> Capabilities {
        Capabilities::IntegralOnly
    }

    /// Returns the decision variables read by this callback to determine feasibility or cuts.
    ///
    /// Presolve disables dual reductions that ignore this callback across variables in `support()`.
    fn support(&self) -> &[model::Var];

    /// Optional dependent variables uniquely determined by `support()` and computed via
    /// [`LazyCallback::complete`]. Must be disjoint from [`LazyCallback::support`].
    fn owned(&self) -> &[model::Var] {
        &[]
    }

    /// Checks whether integral `point` satisfies this callback's implicit constraints.
    ///
    /// Must be deterministic and pure in the coordinates of `support() ∪ owned()`.
    fn check(&self, point: &Point) -> LazyVerdict;

    /// Optionally repairs or completes `owned()` coordinates from `support()` coordinates.
    fn complete(&self, _point: &Point) -> Option<Point> {
        None
    }

    /// Separates globally valid [`LazyCut`]s violated by fractional `point` when
    /// [`LazyCallback::capabilities`] is [`Capabilities::Fractional`].
    fn separate(&self, _point: &RelaxedPoint) -> Vec<LazyCut> {
        Vec::new()
    }

    /// Reports conservative `(down, up)` lock counts on `var`, or `None` to protect `var` from
    /// dual presolve fixing.
    fn locks(&self, _var: model::Var) -> Option<Locks> {
        None
    }

    /// Returns `true` if this family commutes with all variable symmetries of its model.
    fn is_equivariant(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use crate::{lazy, model};

    #[test]
    #[expect(clippy::indexing_slicing, reason = "verifies Index<Var> API")]
    fn lazy_cut_and_point_helpers() {
        let mut m = model::Model::new();
        let x = m.bin_var().expect("x");
        let y = m.bin_var().expect("y");
        let pt = lazy::Point::from_raw(vec![1, 0]);
        assert_eq!(pt[x], 1);
        assert_eq!(pt.int_value(y), Some(0));

        let cut = lazy::LazyCut::le(x + y, 1);
        let verdict = lazy::LazyVerdict::reject([cut]);
        assert!(matches!(verdict, lazy::LazyVerdict::Reject(c) if c.len() == 1));
    }
}
