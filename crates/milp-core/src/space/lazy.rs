//! Constraint families whose rows are generated on demand.
//!
//! A [`Family`] stands for rows that are too many to list. It judges candidate points exactly and
//! answers a rejected one with rows that cut it off. [`Families`] keeps the registered families in
//! identifier order and checks every answer, so a faulty family is reported as
//! [`Error::InvalidLazyRow`] instead of looping the separation.
//!
//! Families charge their effort in [`Ops`], like all other work.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use milp_exact::Rational;

use super::Error;
use crate::clock::Ops;
use crate::coord::{FamilyId, OrigCol};
use crate::index::IndexVec;
use crate::problem::Constraint;
use crate::row_origin::RowRef;

/// Answer of a [`Family`] to a candidate point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The point satisfies every row of the family.
    Satisfied,
    /// The point violates the given rows, which hold for every solution of the model.
    Violated(Vec<Constraint>),
}

/// Number of rows of a family that may stop a column from moving in either direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Locks {
    /// Rows that a decrease may violate.
    pub down_count: u32,
    /// Rows that an increase may violate.
    pub up_count: u32,
}

/// Family of globally valid rows.
pub trait Family: fmt::Debug + Send + Sync {
    /// Returns the identifier under which the family is registered.
    fn id(&self) -> FamilyId;

    /// Returns the columns that rows of this family may use, in ascending order.
    fn support(&self) -> &[OrigCol];

    /// Judges a point with one value per column and adds the effort spent to `ops`.
    ///
    /// Every returned row must be violated by `point`, use only columns of
    /// [`support`](Self::support), and have a [`RowRef::Lazy`] origin that names this family.
    fn check(&self, point: &IndexVec<OrigCol, Rational>, ops: &mut Ops) -> Verdict;

    /// Returns upper limits on the locks that this family places on `col`, or `None` if unknown.
    fn locks(&self, col: OrigCol) -> Option<Locks>;
}

/// Registered families in ascending identifier order.
#[derive(Clone, Debug, Default)]
pub struct Families {
    families: BTreeMap<FamilyId, Arc<dyn Family>>,
}

impl Families {
    /// Registers `families`, verifying unique identifiers and strictly ascending supports.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsortedFamilySupport`] when a family's support is unsorted or contains
    /// duplicates, and [`Error::DuplicateFamily`] when two families share an identifier.
    pub fn new(families: impl IntoIterator<Item = Arc<dyn Family>>) -> Result<Families, Error> {
        let mut table = BTreeMap::new();
        for family in families {
            let id = family.id();
            let support = family.support();
            if !support
                .iter()
                .zip(support.iter().skip(1))
                .all(|(prev, next)| prev < next)
            {
                return Err(Error::UnsortedFamilySupport { family: id });
            }
            if table.insert(id, family).is_some() {
                return Err(Error::DuplicateFamily { family: id });
            }
        }
        Ok(Families { families: table })
    }

    /// Returns the number of families.
    #[must_use]
    pub fn len(&self) -> usize {
        self.families.len()
    }

    /// Returns `true` if no family is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    /// Judges `point` with every family and collects the violated rows in family order.
    ///
    /// The point satisfies all families exactly when the result is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLazyRow`] when a family rejects the point without a row, or with one
    /// that breaks the contract of [`Family::check`], and [`Error::Problem`] when `point` is too
    /// short to evaluate a row.
    pub fn check(
        &self,
        point: &IndexVec<OrigCol, Rational>,
        ops: &mut Ops,
    ) -> Result<Vec<Constraint>, Error> {
        let mut violated = Vec::new();
        for (&id, family) in &self.families {
            let Verdict::Violated(rows) = family.check(point, ops) else {
                continue;
            };
            let invalid = Error::InvalidLazyRow { family: id };
            if rows.is_empty() {
                return Err(invalid);
            }
            for row in rows {
                let is_supported = row
                    .terms
                    .iter()
                    .all(|(col, _)| family.support().binary_search(col).is_ok());
                let is_named = matches!(row.origin, RowRef::Lazy { family, .. } if family == id);
                if !is_supported || !is_named || row.is_satisfied(point)? {
                    return Err(invalid);
                }
                violated.push(row);
            }
        }
        Ok(violated)
    }

    /// Adds up the locks on `col`, or returns `None` when a family that uses it cannot tell.
    #[must_use]
    pub fn locks(&self, col: OrigCol) -> Option<Locks> {
        self.families
            .values()
            .filter(|family| family.support().binary_search(&col).is_ok())
            .try_fold(Locks::default(), |sum, family| {
                let locks = family.locks(col)?;
                Some(Locks {
                    down_count: sum.down_count.saturating_add(locks.down_count),
                    up_count: sum.up_count.saturating_add(locks.up_count),
                })
            })
    }

    /// Returns `true` if no family can stop a move along `direction` of any length.
    #[must_use]
    pub fn is_unlocked_along(&self, direction: &[(OrigCol, Rational)]) -> bool {
        direction.iter().all(|(col, step)| {
            self.locks(*col).is_some_and(|locks| {
                (!step.is_positive() || locks.up_count == 0)
                    && (!step.is_negative() || locks.down_count == 0)
            })
        })
    }
}
