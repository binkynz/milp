//! On-demand lazy constraint families, separation verdicts, capabilities, and column locks.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use std::fmt;
use std::hash;
use std::sync::Arc;

use crate::problem::{column, constraint};
use crate::space;

/// Deterministic work meter passed to [`LazyFamily`] callbacks.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Meter {
    spent: u64,
    reported: u64,
}

impl Meter {
    /// Creates an empty work meter.
    pub const fn new() -> Meter {
        Meter {
            spent: 0,
            reported: 0,
        }
    }

    /// Saturatingly charges `units` of deterministic work to this meter.
    pub fn charge(&mut self, units: u64) {
        self.spent = self.spent.saturating_add(units);
    }

    /// Saturatingly adds `entries` reported by a caller check.
    pub fn report(&mut self, entries: u64) {
        self.reported = self.reported.saturating_add(entries);
    }

    /// Returns total work units charged via [`Meter::charge`].
    pub const fn spent(&self) -> u64 {
        self.spent
    }

    /// Returns total entries reported via [`Meter::report`].
    pub const fn reported(&self) -> u64 {
        self.reported
    }
}

/// A family of globally valid linear constraints separated on demand at integral (and optionally
/// fractional) points.
///
/// Every separated row must name only columns in `support()` and `owned()`, cut off the rejected
/// point, and hold for every feasible solution of the problem.
pub trait LazyFamily {
    /// Unique registration identifier for this family.
    fn id(&self) -> Id;

    /// Whether the family can separate at fractional relaxation points or only integral points.
    fn capabilities(&self) -> Capabilities;

    /// Columns read by the family (protected from dual reductions).
    fn support(&self) -> &[column::Id];

    /// Columns whose values are determined by this family from `support()`.
    fn owned(&self) -> &[column::Id];

    /// Exact feasibility check at an integral `point`, returning [`Verdict::Holds`] or violated
    /// globally valid rows.
    fn check(&self, point: &space::Point, meter: &mut Meter) -> Verdict;

    /// Computes a completed point with `owned()` columns set to their exact family values, or
    /// `None` if no valid completion exists.
    fn complete(&self, point: &space::Point, meter: &mut Meter) -> Option<space::Point>;

    /// Evaluates `owned()` column values in place into `out` from raw column `values`.
    ///
    /// Default implementation delegates to [`LazyFamily::complete`].
    fn evaluate_owned(&self, values: &[i64], out: &mut [i64], meter: &mut Meter) -> Evaluated {
        if out.len() != self.owned().len()
            || self.owned().iter().any(|col| col.slot() >= values.len())
            || self.support().iter().any(|col| col.slot() >= values.len())
        {
            return Evaluated::Mismatch;
        }
        let point = space::Point::new(values.to_vec());
        let Some(completed) = self.complete(&point, meter) else {
            return Evaluated::Refused;
        };
        if self
            .owned()
            .iter()
            .any(|&col| completed.value(col).is_none())
        {
            return Evaluated::Mismatch;
        }
        for (dst, &col) in out.iter_mut().zip(self.owned()) {
            let Some(val) = completed.value(col) else {
                return Evaluated::Mismatch;
            };
            *dst = val;
        }

        Evaluated::Counted
    }

    /// Separates globally valid linear constraints violated by a floating-point relaxation
    /// `point` into `out`.
    fn separate(
        &self,
        point: &space::Relaxed,
        out: &mut Vec<constraint::LinearConstraint>,
        meter: &mut Meter,
    );

    /// Returns conservative up/down lock counts on `column`, or `None` to disable dual reductions
    /// on that column.
    fn locks(&self, column: column::Id) -> Option<Locks>;

    /// Returns whether this lazy family commutes with problem symmetries.
    ///
    /// Non-equivariant families (`false`, the default) freeze every column they lock or touch as a
    /// singleton color during symmetry detection.
    fn is_equivariant(&self) -> bool {
        false
    }
}

/// Separation capability declared by a [`LazyFamily`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Capabilities {
    /// Family separates at both fractional relaxation points and integral points.
    Fractional,
    /// Family only checks and separates at integral points.
    IntegralOnly,
}

/// Outcome of [`LazyFamily::evaluate_owned`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Evaluated {
    /// Owned column values were written into the output slice.
    Counted,
    /// No feasible completion exists for the given support values.
    Refused,
    /// Slice dimensions or column slots were incompatible with the family.
    Mismatch,
}

/// Ordered collection of [`LazyFamily`] handles attached to a problem.
///
/// Equality compares handle identity and order; hashing hashes family [`Id`]s in order.
#[derive(Clone, Default)]
pub struct Families {
    families: Vec<Arc<dyn LazyFamily + Send + Sync>>,
}

impl Families {
    /// Creates a lazy-family collection from handles in strictly increasing [`Id`] order.
    pub fn new(families: Vec<Arc<dyn LazyFamily + Send + Sync>>) -> Families {
        Families { families }
    }

    /// Returns `true` if no lazy families are registered.
    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    /// Returns the number of registered lazy families.
    pub fn len(&self) -> usize {
        self.families.len()
    }

    /// Iterates over registered family handles in id order.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn LazyFamily + Send + Sync>> {
        self.families.iter()
    }

    /// Borrows all families as trait-object references in id order.
    pub fn listed(&self) -> Vec<&dyn LazyFamily> {
        self.families
            .iter()
            .map(|family| {
                let family: &dyn LazyFamily = family.as_ref();
                family
            })
            .collect()
    }

    /// Returns `true` iff family [`Id`]s are strictly increasing.
    pub fn ordered(&self) -> bool {
        self.families.windows(2).all(|pair| match pair {
            [first, second] => first.id() < second.id(),
            _ => true,
        })
    }

    fn keys(&self) -> impl Iterator<Item = (Id, usize)> + '_ {
        self.families
            .iter()
            .map(|family| (family.id(), Arc::as_ptr(family).cast::<()>() as usize))
    }
}

impl fmt::Debug for Families {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_list()
            .entries(self.families.iter().map(|family| family.id()))
            .finish()
    }
}

impl PartialEq for Families {
    fn eq(&self, other: &Families) -> bool {
        self.keys().eq(other.keys())
    }
}

impl Eq for Families {}

impl hash::Hash for Families {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        for family in &self.families {
            family.id().hash(state);
        }
    }
}

/// Unique registration identifier for a [`LazyFamily`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Creates a family identifier from a `u32`.
    pub fn new(value: u32) -> Id {
        Id(value)
    }

    /// Returns the underlying `u32` value.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Upward and downward lock counts reported by [`LazyFamily::locks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Locks {
    down: u32,
    up: u32,
}

impl Locks {
    /// Creates a lock count pair `(down, up)`.
    pub fn new(down: u32, up: u32) -> Locks {
        Locks { down, up }
    }

    /// Number of implicit constraints potentially violated by decreasing the column.
    pub fn down(&self) -> u32 {
        self.down
    }

    /// Number of implicit constraints potentially violated by increasing the column.
    pub fn up(&self) -> u32 {
        self.up
    }
}

/// Provenance of a candidate shown to lazy families (used for tracing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// Integral node LP optimum.
    Node,
    /// Primal heuristic or completion candidate.
    Heuristic,
    /// Caller-supplied warm start.
    Start,
    /// Candidate offered directly by the caller.
    Caller,
}

/// Result of [`LazyFamily::check`] on an integral point.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// The point satisfies every constraint in the family.
    Holds,
    /// The point violates one or more constraints; `rows` cut it off and hold globally.
    Violated {
        /// Violated globally valid linear constraints in family order.
        rows: Vec<constraint::LinearConstraint>,
    },
}

#[cfg(test)]
mod tests {
    use crate::problem::{column, constraint};
    use crate::space::lazy::LazyFamily as _;
    use crate::space::{self, lazy};

    struct Doubling {
        support: Vec<column::Id>,
        owned: Vec<column::Id>,
    }

    impl lazy::LazyFamily for Doubling {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(0)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &self.owned
        }

        fn check(&self, _point: &space::Point, _meter: &mut lazy::Meter) -> lazy::Verdict {
            lazy::Verdict::Holds
        }

        fn complete(&self, pt: &space::Point, meter: &mut lazy::Meter) -> Option<space::Point> {
            meter.charge(5);
            let input = pt.value(*self.support.first()?)?;
            if input < 0 {
                return None;
            }
            let mut values = pt.values().to_vec();
            if let Some(slot) = values.get_mut(self.owned.first()?.slot()) {
                *slot = input.saturating_mul(2);
            }

            Some(space::Point::new(values))
        }

        fn separate(
            &self,
            _point: &space::Relaxed,
            _out: &mut Vec<constraint::LinearConstraint>,
            _meter: &mut lazy::Meter,
        ) {
        }

        fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    #[test]
    fn evaluate_owned_default_delegates_to_complete() {
        let family = Doubling {
            support: vec![column::Id::new(0)],
            owned: vec![column::Id::new(1)],
        };
        let mut meter = lazy::Meter::default();
        let mut out = [0_i64];

        assert_eq!(
            family.evaluate_owned(&[7, 0], &mut out, &mut meter),
            lazy::Evaluated::Counted
        );
        assert_eq!(out, [14]);

        assert_eq!(
            family.evaluate_owned(&[-1, 0], &mut out, &mut meter),
            lazy::Evaluated::Refused
        );

        let mut wrong_len = [0_i64, 0];
        assert_eq!(
            family.evaluate_owned(&[7, 0], &mut wrong_len, &mut meter),
            lazy::Evaluated::Mismatch
        );

        let mut out = [99_i64];
        let before = meter.spent();
        assert_eq!(
            family.evaluate_owned(&[7], &mut out, &mut meter),
            lazy::Evaluated::Mismatch
        );
        assert_eq!(out, [99]);
        assert_eq!(meter.spent(), before);

        let short_support = Doubling {
            support: vec![column::Id::new(2)],
            owned: vec![column::Id::new(0)],
        };
        let mut out = [77_i64];
        assert_eq!(
            short_support.evaluate_owned(&[7, 0], &mut out, &mut meter),
            lazy::Evaluated::Mismatch
        );
        assert_eq!(out, [77]);
        assert_eq!(meter.spent(), before);
    }
}
