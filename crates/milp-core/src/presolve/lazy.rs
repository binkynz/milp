//! Adapter lifting caller lazy-constraint families across presolve reductions.

use std::sync::Arc;

use crate::control::work;
use crate::model::{column, row};
use crate::presolve::postsolve;
use crate::space::{lazy, point};

/// Lazy-constraint family of an original problem adapted to run over a presolved problem.
///
/// Every point presented to the family is uncrushed back to original columns, emitted rows are
/// crushed onto reduced columns, and completions are crushed back. Support and owned columns map
/// directly to their kept reduced column identifiers.
pub struct Reduced {
    family: Arc<dyn lazy::LazyFamily + Send + Sync>,
    postsolve: Arc<postsolve::Postsolve>,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
}

impl Reduced {
    /// Wraps `family` so it operates on the reduced problem associated with `postsolve`.
    pub fn new(
        family: Arc<dyn lazy::LazyFamily + Send + Sync>,
        postsolve: Arc<postsolve::Postsolve>,
    ) -> Reduced {
        let kept = |columns: &[column::Id]| -> Vec<column::Id> {
            columns
                .iter()
                .filter_map(|column| match postsolve.status(*column) {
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

        Reduced {
            family,
            postsolve,
            support,
            owned,
        }
    }

    // A row over original columns over the reduced ones; none where a column it names left the
    // reduced problem, which presolve never does to a family's column.
    fn row(&self, row: &row::Row) -> Option<row::Row> {
        let (terms, range) = self.postsolve.crush_row(row.terms(), row.range())?;
        let mut terms: Vec<(column::Id, i64)> =
            terms.into_iter().filter(|(_, value)| *value != 0).collect();
        terms.sort_by_key(|(id, _)| *id);

        Some(row::Row::new(terms, range, row.origin()))
    }
}

impl lazy::LazyFamily for Reduced {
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

    // A row that cannot be read over the reduced columns is dropped and the point is still
    // rejected; where that leaves a node's own point rejected with no row, the search stops
    // with an invariant error rather than close on it.
    fn check(&self, point: &point::Point, meter: &mut work::Meter) -> lazy::Verdict {
        let original = self.postsolve.uncrush(point);

        match self.family.check(&original, meter) {
            lazy::Verdict::Holds => lazy::Verdict::Holds,
            lazy::Verdict::Violated { rows } => lazy::Verdict::Violated {
                rows: rows.iter().filter_map(|row| self.row(row)).collect(),
            },
        }
    }

    fn complete(&self, point: &point::Point, meter: &mut work::Meter) -> Option<point::Point> {
        let original = self.postsolve.uncrush(point);
        let completed = self.family.complete(&original, meter)?;

        self.postsolve.crush(completed)
    }

    fn separate(&self, point: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut work::Meter) {
        let original = self.postsolve.uncrush_relaxed(point.clone());
        let mut stated = Vec::new();
        self.family.separate(&original, &mut stated, meter);
        out.extend(stated.iter().filter_map(|row| self.row(row)));
    }

    fn locks(&self, column: column::Id) -> Option<lazy::Locks> {
        self.family.locks(self.postsolve.original(column)?)
    }
}
