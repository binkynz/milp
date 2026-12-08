//! Adapter lifting caller lazy-constraint families across presolve reductions.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::Arc;

use milp_core::model::{column, row};
use milp_core::space::{lazy, point};

use crate::postsolve;

/// Lazy-constraint family of an original problem adapted to run over a presolved problem.
///
/// Every point presented to the family is uncrushed back to original columns, emitted rows are
/// crushed onto reduced columns, and completions are crushed back. Support and owned columns map
/// directly to their kept reduced column identifiers.
#[non_exhaustive]
#[derive(Clone)]
pub struct ReducedFamily {
    family: Arc<dyn lazy::LazyFamily + Send + Sync>,
    postsolve: Arc<postsolve::Postsolve>,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
}

impl ReducedFamily {
    /// Wraps `family` so it operates on the reduced problem associated with `postsolve`.
    #[must_use]
    pub fn new(
        family: Arc<dyn lazy::LazyFamily + Send + Sync>,
        postsolve: Arc<postsolve::Postsolve>,
    ) -> Self {
        let kept = |columns: &[column::Id]| -> Vec<column::Id> {
            columns
                .iter()
                .filter_map(|col| match postsolve.status(*col) {
                    Some(postsolve::Fate::Kept(id)) => Some(id),
                    _ => None,
                })
                .collect()
        };
        let support = kept(family.support());
        let owned = kept(family.owned());
        debug_assert_eq!(
            (support.len(), owned.len()),
            (family.support().len(), family.owned().len()),
            "presolve keeps every column a lazy family names"
        );

        Self {
            family,
            postsolve,
            support,
            owned,
        }
    }

    fn row(&self, orig_row: &row::Row) -> Option<row::Row> {
        let (terms, range) = self
            .postsolve
            .crush_row(orig_row.terms(), orig_row.domain_range())?;
        let mut terms: Vec<(column::Id, i64)> =
            terms.into_iter().filter(|(_, value)| *value != 0).collect();
        terms.sort_by_key(|(id, _)| *id);

        Some(row::Row::from_domain(terms, range, orig_row.origin()))
    }
}

impl lazy::LazyFamily for ReducedFamily {
    fn id(&self) -> lazy::Id {
        self.family.id()
    }

    fn capabilities(&self) -> lazy::Capabilities {
        self.family.capabilities()
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, pt: &point::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
        let original = self.postsolve.uncrush(pt);

        match self.family.check(&original, meter) {
            lazy::Verdict::Holds => lazy::Verdict::Holds,
            lazy::Verdict::Violated { rows } => lazy::Verdict::Violated {
                rows: rows.iter().filter_map(|r| self.row(r)).collect(),
            },
        }
    }

    fn complete(&self, pt: &point::Point, meter: &mut lazy::Meter) -> Option<point::Point> {
        let original = self.postsolve.uncrush(pt);
        let completed = self.family.complete(&original, meter)?;

        self.postsolve.crush(completed)
    }

    fn separate(&self, pt: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut lazy::Meter) {
        let original = self.postsolve.uncrush_relaxed(pt.clone());
        let mut stated = Vec::new();
        self.family.separate(&original, &mut stated, meter);
        out.extend(stated.iter().filter_map(|r| self.row(r)));
    }

    fn locks(&self, col: column::Id) -> Option<lazy::Locks> {
        self.family.locks(self.postsolve.original(col)?)
    }

    fn is_equivariant(&self) -> bool {
        self.family.is_equivariant()
    }
}
