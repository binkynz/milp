//! Node column domains, intervals, and exact integer assignment extraction.

use milp_simplex::{bound, column as engine_column, engine};

use crate::lp::{change, column, map, vertex};
use crate::model::column as core_column;

/// Every column's current interval at a search node, paired with steering flags for free sides.
///
/// Steering is empty when every problem column side is finite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Domain {
    boxes: Vec<Interval>,
    steering: Vec<engine_column::Steering>,
}

impl Domain {
    /// Creates a domain from finite column intervals with no free sides.
    pub fn new(boxes: Vec<Interval>) -> Domain {
        Domain {
            boxes,
            steering: Vec::new(),
        }
    }

    /// Reads the current column boxes from `engine` for `map`, pairing them with `steering`.
    ///
    /// Returns `None` if any column bound is unavailable in `engine`.
    pub fn read(
        engine: &engine::Engine,
        map: &map::Map,
        steering: Vec<engine_column::Steering>,
    ) -> Option<Domain> {
        let boxes = map
            .columns()
            .map(|(id, _)| {
                let bounds = engine.bounds(bound::Target::Column(id.column()))?;

                Some(Interval::new(bounds.lower(), bounds.upper()))
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Domain { boxes, steering })
    }

    /// Replaces the column intervals while preserving free-side steering flags.
    pub fn reboxed(&self, boxes: Vec<Interval>) -> Domain {
        Domain {
            boxes,
            steering: self.steering.clone(),
        }
    }

    /// Returns the interval of node LP column `id`.
    pub fn of(&self, id: column::Id) -> Option<Interval> {
        self.boxes.get(id.slot()).copied()
    }

    /// Returns whether any column side in this domain is free (steering only).
    pub fn free(&self) -> bool {
        !self.steering.is_empty()
    }

    /// Returns the proof-level `(lower, upper)` sides of column `id`.
    pub fn sides(&self, id: column::Id) -> Option<(core_column::Side, core_column::Side)> {
        let steering = self
            .steering
            .get(id.slot())
            .copied()
            .unwrap_or(engine_column::Steering::NONE);

        Some(self.of(id)?.sides(steering))
    }

    /// Returns whether column `id` is fixed by two genuine bounds (neither side steering only).
    pub fn settled(&self, id: column::Id) -> bool {
        let steering = self
            .steering
            .get(id.slot())
            .copied()
            .unwrap_or(engine_column::Steering::NONE);

        self.of(id)
            .is_some_and(|interval| interval.fixed() && !steering.lower && !steering.upper)
    }

    /// Returns a narrowed copy of this domain after applying all `changes`.
    ///
    /// Changes outside the domain's column range are ignored.
    pub fn with(&self, changes: &[change::Change]) -> Domain {
        let mut ordered: Vec<&change::Change> = changes.iter().collect();
        ordered.sort_by_key(|change| change.column().slot());
        let mut pending = ordered.into_iter().peekable();
        let boxes = self
            .boxes
            .iter()
            .enumerate()
            .map(|(slot, interval)| {
                std::iter::from_fn(|| pending.next_if(|change| change.column().slot() == slot))
                    .fold(*interval, Interval::narrowed)
            })
            .collect();

        Domain {
            boxes,
            steering: self.steering.clone(),
        }
    }

    /// Returns the deterministic entry work read by [`Domain::with`] for `changes`.
    pub fn entries(&self, changes: &[change::Change]) -> u64 {
        match changes.is_empty() {
            true => 0,
            false => (self.boxes.len() as u64).saturating_add(changes.len() as u64),
        }
    }

    /// Extracts the integer assignment for a domain whose integer columns are fixed.
    ///
    /// Reads each integer column directly from its box lower bound rather than rounding `vertex`,
    /// because a basic fixed column can deviate by simplex tolerance. Continuous columns are
    /// rounded from `vertex`.
    pub fn assignment(&self, map: &map::Map, vertex: &vertex::Vertex) -> Vec<i64> {
        map.columns()
            .map(|(id, kind)| match (kind, self.of(id)) {
                (core_column::Integrality::Integer, Some(interval)) => interval.lower(),
                _ => vertex.rounded_at(id),
            })
            .collect()
    }

    /// Returns all column intervals in canonical slot order.
    pub fn boxes(&self) -> &[Interval] {
        &self.boxes
    }

    /// Consumes this domain into its raw `(intervals, steering)` tables.
    pub fn into_parts(self) -> (Vec<Interval>, Vec<engine_column::Steering>) {
        (self.boxes, self.steering)
    }

    /// Reassembles a domain from intervals and steering flags returned by [`Domain::into_parts`].
    pub fn steered(boxes: Vec<Interval>, steering: Vec<engine_column::Steering>) -> Domain {
        Domain { boxes, steering }
    }
}

/// Closed integer interval `[lower, upper]` for a column or row logical at a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interval {
    lower: i64,
    upper: i64,
}

impl Interval {
    /// Creates an interval `[lower, upper]`.
    pub fn new(lower: i64, upper: i64) -> Interval {
        Interval { lower, upper }
    }

    /// Returns the lower endpoint of the interval.
    pub fn lower(&self) -> i64 {
        self.lower
    }

    /// Returns the upper endpoint of the interval.
    pub fn upper(&self) -> i64 {
        self.upper
    }

    /// Returns this interval narrowed by `change` (never widening either side).
    pub fn narrowed(self, change: &change::Change) -> Interval {
        match change.side() {
            bound::Side::Lower => Interval::new(self.lower.max(change.value()), self.upper),
            bound::Side::Upper => Interval::new(self.lower, self.upper.min(change.value())),
        }
    }

    /// Returns whether `lower >= upper`.
    pub fn fixed(&self) -> bool {
        self.lower >= self.upper
    }

    /// Returns proof-level `(lower, upper)` sides, treating steering or magnitude-limit endpoints
    /// as [`core_column::Side::Free`].
    pub fn sides(
        &self,
        steering: engine_column::Steering,
    ) -> (core_column::Side, core_column::Side) {
        let side = |free: bool, value: i64| match free {
            true => core_column::Side::Free,
            false => core_column::Side::Finite(value),
        };

        (
            side(
                steering.lower || self.lower <= -engine_column::Bounds::LIMIT,
                self.lower,
            ),
            side(
                steering.upper || self.upper >= engine_column::Bounds::LIMIT,
                self.upper,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::column;

    use crate::lp::{domain, formulation, vertex};
    use crate::model::column as core_column;
    use crate::model::{builder, level};

    // A fixed column the engine holds basic can come back off its value by more than the
    // integrality tolerance, so the box's one assignment is read from the box, never rounded from
    // the vertex, which here would give -3 for the last column.
    #[test]
    fn a_fixed_box_gives_its_assignment_whatever_the_vertex() {
        let mut built = builder::Builder::new();
        let ids: Vec<_> = [
            (0, 5, core_column::Integrality::Integer),
            (0, 9, core_column::Integrality::Continuous),
            (-4, 4, core_column::Integrality::Integer),
        ]
        .into_iter()
        .map(|(lower, upper, kind)| {
            built
                .column(column::Bounds::new(lower, upper).unwrap(), kind)
                .unwrap()
        })
        .collect();
        let objective = built
            .objective(ids.iter().map(|id| (*id, 1)).collect())
            .unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let formulation = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let map = formulation.map();
        let boxes = domain::Domain::new(vec![
            domain::Interval::new(3, 3),
            domain::Interval::new(0, 9),
            domain::Interval::new(-2, -2),
        ]);
        let vertex = vertex::Vertex::new(vec![3.0 + 10.0 * vertex::Vertex::INTEGRALITY, 6.6, -2.6]);

        assert!(!vertex.integral(map));
        assert_eq!(boxes.assignment(map, &vertex), vec![3, 7, -2]);
    }

    mod merged {
        use proptest::prelude::*;

        use milp_simplex::{bound, column as engine_column};

        use crate::lp::{change, column, domain};
        use crate::testing::columns;

        // The form the merge replaced: every box compared with every change, each column's changes
        // folded in their order.
        fn compared(
            boxes: &[domain::Interval],
            changes: &[change::Change],
        ) -> Vec<domain::Interval> {
            boxes
                .iter()
                .enumerate()
                .map(|(slot, interval)| {
                    changes
                        .iter()
                        .filter(|change| change.column().slot() == slot)
                        .fold(*interval, domain::Interval::narrowed)
                })
                .collect()
        }

        fn column(slot: u32) -> column::Id {
            column::Id::new(
                columns::Columns::new(engine_column::Bounds::new(0, 1).unwrap())
                    .at(slot)
                    .unwrap(),
            )
        }

        fn boxes() -> impl Strategy<Value = Vec<domain::Interval>> {
            prop::collection::vec(
                (-6i64..6, 0i64..8)
                    .prop_map(|(lower, width)| domain::Interval::new(lower, lower + width)),
                0..24,
            )
        }

        fn changes() -> impl Strategy<Value = Vec<change::Change>> {
            prop::collection::vec(
                (0u32..28, any::<bool>(), -8i64..10).prop_map(|(slot, lower, value)| {
                    let side = match lower {
                        true => bound::Side::Lower,
                        false => bound::Side::Upper,
                    };
                    change::Change::new(column(slot), side, value)
                }),
                0..40,
            )
        }

        proptest! {
            // The merge by column gives the domain the comparison of every box with every change gave,
            // over random boxes and change lists in any column order, with repeats, both sides, values
            // inside, outside and across the box, and changes past the last box; and it reads every box
            // and every change once, and nothing for no change, which leaves the domain as it is.
            #[test]
            fn a_domain_narrowed_by_a_merge_is_the_one_every_comparison_gave(
                boxes in boxes(),
                changes in changes(),
            ) {
                let domain = domain::Domain::new(boxes.clone());

                prop_assert_eq!(
                    domain.with(&changes),
                    domain.reboxed(compared(&boxes, &changes))
                );
                prop_assert_eq!(
                    domain.entries(&changes),
                    match changes.is_empty() {
                        true => 0,
                        false => boxes.len() as u64 + changes.len() as u64,
                    }
                );
                prop_assert_eq!(domain.with(&[]), domain.clone());
                prop_assert_eq!(domain.entries(&[]), 0);
            }
        }
    }
}
