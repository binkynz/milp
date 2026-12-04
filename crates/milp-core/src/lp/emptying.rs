//! Certificate witnesses for nodes emptied without an LP solve.

use std::collections::BTreeMap;

use milp_simplex::bound;

use crate::lp::{self, change, column, propagation, stating, trail};
use crate::{certificate, cut};

/// Builds [`certificate::Emptied`] payloads from the node LP's active trail.
///
/// Used when a node box is emptied by propagation, direct bound crossing, or a learned-row
/// sweep without invoking the simplex engine.
pub struct Emptying<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Emptying<'a> {
    /// Creates an emptying witness builder over `lp`.
    pub fn new(lp: &'a lp::NodeLp) -> Emptying<'a> {
        Emptying { lp }
    }

    /// Builds an emptying witness for a propagation run at `depth` whose conflicting row `source`
    /// could not be satisfied after deriving `log`.
    ///
    /// Returns `None` if `source` names a row that is neither a problem row nor a recorded cut.
    pub fn propagated(
        &self,
        log: &[propagation::Derived],
        source: propagation::Emptied,
        depth: u32,
    ) -> Option<certificate::Emptied> {
        let (line, column) = match source {
            propagation::Emptied::Line { line, .. } => (line, None),
            propagation::Emptied::Column { column, line, .. } => (line, Some(column)),
        };
        let column = column.map(column::Id::problem);
        let crossing = match self.named(line) {
            certificate::Named::Problem(row) => certificate::Crossing::Row { row, column },
            certificate::Named::Record(at) => certificate::Crossing::Record { at, column },
            certificate::Named::Cut => return None,
        };
        let first = self.lp.trail().entries().len();
        let mut steps = stating::Stating::steps(self.lp);
        steps.extend(log.iter().map(|derived| {
            let premise = match self.named(derived.source()) {
                certificate::Named::Problem(row) => certificate::Premise::Row(row),
                certificate::Named::Record(at) => certificate::Premise::Record(at),
                certificate::Named::Cut => certificate::Premise::Unstated,
            };

            certificate::Step::new(
                change::Change::new(derived.column(), derived.side(), derived.value()).problem(),
                derived.previous(),
                premise,
                depth,
                first.saturating_add(derived.start()),
            )
        }));

        Some(certificate::Emptied::new(steps, crossing))
    }

    /// Builds an emptying witness from the first change in `changes` that crosses the column's
    /// opposing bound currently in force on the trail.
    ///
    /// Returns `None` if no change crosses a current bound.
    pub fn crossed(
        &self,
        changes: impl IntoIterator<Item = (change::Change, trail::Reason, u32)>,
    ) -> Option<certificate::Emptied> {
        let trail = self.lp.trail();
        let (crossed, reason, depth) = changes.into_iter().find(|(change, _, _)| {
            trail
                .current(change.column())
                .is_some_and(|(lower, upper)| match change.side() {
                    bound::Side::Lower => change.value() > upper,
                    bound::Side::Upper => change.value() < lower,
                })
        })?;
        let previous =
            trail
                .current(crossed.column())
                .map(|(lower, upper)| match crossed.side() {
                    bound::Side::Lower => lower,
                    bound::Side::Upper => upper,
                })?;
        let step = certificate::Step::new(
            crossed.problem(),
            previous,
            stating::Stating::premise(self.lp, reason),
            depth,
            trail.entries().len(),
        );

        Some(certificate::Emptied::new(
            stating::Stating::steps(self.lp),
            certificate::Crossing::Bound(step),
        ))
    }

    /// Builds an emptying witness for a learned-row sweep at `depth` that left no point for row
    /// record `at` after applying `readings` on top of the trail.
    ///
    /// Returns `None` if any referenced column is missing from the trail.
    pub fn swept<'c>(
        &self,
        readings: impl IntoIterator<Item = (&'c [change::Change], trail::Reason)>,
        at: cut::RowRef,
        depth: u32,
    ) -> Option<certificate::Emptied> {
        let trail = self.lp.trail();
        let mut steps = stating::Stating::steps(self.lp);
        let mut narrowed: BTreeMap<column::Id, (i64, i64)> = BTreeMap::new();
        for (changes, reason) in readings {
            let premise = stating::Stating::premise(self.lp, reason);
            for change in changes {
                let column = change.column();
                let (lower, upper) = match narrowed.get(&column) {
                    Some(sides) => *sides,
                    None => trail.current(column)?,
                };
                let (previous, sides) = match change.side() {
                    bound::Side::Lower => (lower, (change.value().max(lower), upper)),
                    bound::Side::Upper => (upper, (lower, change.value().min(upper))),
                };
                narrowed.insert(column, sides);
                let place = steps.len();
                steps.push(certificate::Step::new(
                    change.problem(),
                    previous,
                    premise,
                    depth,
                    place,
                ));
            }
        }

        Some(certificate::Emptied::new(
            steps,
            certificate::Crossing::Record { at, column: None },
        ))
    }

    fn named(&self, line: propagation::Line) -> certificate::Named {
        match line {
            propagation::Line::Held(row) => certificate::Named::Problem(row),
            propagation::Line::Row(id) => stating::Stating::named(self.lp, id),
        }
    }
}
