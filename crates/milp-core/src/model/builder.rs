//! Canonical insertion-order builder for [`problem::MipProblem`] with activity reachability checks.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_simplex::{column as engine_column, row as engine_row};

use crate::model::{annotation, column, indicator, level, objective, priority, problem, row, tie};
use crate::{domain, invariant};

/// Builds a [`problem::MipProblem`] in canonical insertion order.
///
/// Columns, rows, objectives, and levels are assigned dense ids as added, and each addition may
/// reference only items added before it.
#[derive(Clone, Debug, Default)]
pub struct Builder {
    columns: Vec<column::Column>,
    rows: Vec<row::Row>,
    indicators: Vec<indicator::Indicator>,
    objectives: Vec<objective::Objective>,
    levels: Vec<level::Level>,
    tie: Vec<tie::Entry>,
    priorities: Option<priority::Order>,
    annotations: Vec<annotation::Entry>,
}

impl Builder {
    /// Creates an empty problem builder.
    pub fn new() -> Builder {
        Builder::default()
    }

    /// Adds a finite-bounded column and returns its [`column::Id`].
    pub fn column(
        &mut self,
        bounds: engine_column::Bounds,
        integrality: column::Integrality,
    ) -> Result<column::Id, invariant::Error> {
        let slot = u32::try_from(self.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::column"))?;

        self.columns.push(column::Column::new(bounds, integrality));
        Ok(column::Id::new(slot))
    }

    /// Adds a finite-bounded [`domain::Bounds`] column and returns its [`column::Id`].
    pub fn column_domain(
        &mut self,
        bounds: domain::Bounds,
        integrality: column::Integrality,
    ) -> Result<column::Id, invariant::Error> {
        let slot = u32::try_from(self.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::column_domain"))?;

        self.columns
            .push(column::Column::from_domain(bounds, integrality));
        Ok(column::Id::new(slot))
    }

    /// Adds a column constructed via [`column::Column::sided`] (which may have free sides).
    pub fn sided(&mut self, column: column::Column) -> Result<column::Id, invariant::Error> {
        let slot = u32::try_from(self.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::sided"))?;

        self.columns.push(column);
        Ok(column::Id::new(slot))
    }

    /// Adds a pre-built [`column::Column`] and returns its [`column::Id`].
    pub fn add_column(&mut self, column: column::Column) -> Result<column::Id, invariant::Error> {
        let slot = u32::try_from(self.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::add_column"))?;

        self.columns.push(column);
        Ok(column::Id::new(slot))
    }

    /// Adds a linear row after verifying its range is reachable over the columns' current sides.
    ///
    /// Returns [`Error::Unreachable`] if no point within the columns' sides satisfies `range`, or
    /// [`Error::Invariant`] on unknown column ids or `i128` activity overflow.
    pub fn row(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: engine_row::Range,
        origin: row::Origin,
    ) -> Result<row::Id, Error> {
        let at = || invariant::Error::new(&"builder::row");
        let activity = row::Activity::of(&terms, &self.columns).ok_or_else(at)?;
        if !activity.meets(range) {
            return Err(Error::Unreachable);
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| at())?;

        self.rows.push(row::Row::new(terms, range, origin));
        Ok(row::Id::new(slot))
    }

    /// Adds a linear row using a [`domain::Range`] after verifying its range is reachable over the
    /// columns' current sides.
    ///
    /// Returns [`Error::Unreachable`] if no point within the columns' sides satisfies `range`, or
    /// [`Error::Invariant`] on unknown column ids or `i128` activity overflow.
    pub fn row_domain(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        origin: row::Origin,
    ) -> Result<row::Id, Error> {
        self.add_row(row::Row::from_domain(terms, range, origin))
    }

    /// Adds a pre-built linear [`row::Row`] after verifying its range is reachable over the
    /// columns' current sides.
    ///
    /// Returns [`Error::Unreachable`] if no point within the columns' sides satisfies the row's
    /// range, or [`Error::Invariant`] on unknown column ids or `i128` activity overflow.
    pub fn add_row(&mut self, row: row::Row) -> Result<row::Id, Error> {
        let at = || invariant::Error::new(&"builder::add_row");
        let activity = row::Activity::of(row.terms(), &self.columns).ok_or_else(at)?;
        if !activity.meets(row.range()) {
            return Err(Error::Unreachable);
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| at())?;

        self.rows.push(row);
        Ok(row::Id::new(slot))
    }

    /// Adds a minimized linear objective over previously added columns.
    pub fn objective(
        &mut self,
        terms: Vec<(column::Id, i64)>,
    ) -> Result<objective::Id, invariant::Error> {
        let at = || invariant::Error::new(&"builder::objective");
        if !self.known(&terms) {
            return Err(at());
        }
        let slot = u32::try_from(self.objectives.len()).map_err(|_| at())?;

        self.objectives.push(objective::Objective::new(terms));
        Ok(objective::Id::new(slot))
    }

    /// Adds a lexicographic [`level::Level`] referencing previously added objective and optional
    /// hold row.
    pub fn level(&mut self, level: level::Level) -> Result<level::Id, invariant::Error> {
        let at = || invariant::Error::new(&"builder::level");
        let objective = self.objectives.get(level.objective().slot()).is_some();
        let row = level
            .row()
            .is_none_or(|row| self.rows.get(row.slot()).is_some());
        if !objective || !row {
            return Err(at());
        }
        let slot = u32::try_from(self.levels.len()).map_err(|_| at())?;

        self.levels.push(level);
        Ok(level::Id::new(slot))
    }

    /// Records an indicator constraint backed by an already added row of the exact form
    /// `forced + U * literal <= U` with binary `literal` and finite `forced` upper bound `0 < u <= U`.
    pub fn indicator(
        &mut self,
        literal: column::Id,
        forced: column::Id,
        row: row::Id,
    ) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"builder::indicator");
        let stated = self.rows.get(row.slot()).ok_or_else(at)?;
        let switch = self.columns.get(literal.slot()).ok_or_else(at)?;
        let held = self.columns.get(forced.slot()).ok_or_else(at)?;
        let engine_row::Range::AtMost(scale) = stated.range() else {
            return Err(at());
        };
        let binary = switch.integrality() == column::Integrality::Integer
            && switch.bounds().lower() == 0
            && switch.bounds().upper() == 1;
        let terms = match stated.terms() {
            [first, second] => [*first, *second],
            _ => return Err(at()),
        };
        let exact =
            terms == [(forced, 1), (literal, scale)] || terms == [(literal, scale), (forced, 1)];
        let upper = held.finite().ok_or_else(at)?.upper();
        if literal == forced || !binary || !exact || upper <= 0 || scale < upper {
            return Err(at());
        }

        self.indicators
            .push(indicator::Indicator::new(literal, forced, row));
        Ok(())
    }

    /// Sets explicit branching priority classes for all currently added columns.
    pub fn priorities(
        &mut self,
        classes: Vec<Option<priority::Class>>,
        indicators: Option<priority::Class>,
    ) -> Result<(), invariant::Error> {
        if classes.len() != self.columns.len() {
            return Err(invariant::Error::new(&"builder::priorities"));
        }

        self.priorities = Some(priority::Order::new(classes, indicators));
        Ok(())
    }

    /// Appends a tie-breaking entry on a finite-bounded integer column.
    pub fn tie(&mut self, entry: tie::Entry) -> Result<(), invariant::Error> {
        let integer = self
            .columns
            .get(entry.column().slot())
            .is_some_and(|listed| {
                listed.integrality() == column::Integrality::Integer && listed.finite().is_some()
            });
        if !integer {
            return Err(invariant::Error::new(&"builder::tie"));
        }

        self.tie.push(entry);
        Ok(())
    }

    /// Attaches one steering annotation entry per column or per row under a unique declared key.
    pub fn annotate(
        &mut self,
        key: annotation::Key,
        target: annotation::Target,
        values: Vec<Option<u32>>,
    ) -> Result<(), invariant::Error> {
        let count = match target {
            annotation::Target::Columns => self.columns.len(),
            annotation::Target::Rows => self.rows.len(),
        };
        let declared = self.annotations.iter().any(|listed| listed.key() == key);
        if values.len() != count || declared {
            return Err(invariant::Error::new(&"builder::annotate"));
        }

        self.annotations
            .push(annotation::Entry::new(key, target, values));
        Ok(())
    }

    /// Finalizes the builder into an immutable [`problem::MipProblem`], inferring branching
    /// priorities from row patterns and annotations when none were set explicitly.
    pub fn build(self) -> problem::MipProblem {
        let annotations = annotation::Annotations::new(self.annotations);
        let priorities = self.priorities.unwrap_or_else(|| {
            priority::Pattern::new(&self.columns, &self.rows, &annotations).order()
        });

        problem::MipProblem::new(
            column::Columns::new(self.columns),
            row::Rows::new(self.rows),
            indicator::Indicators::new(self.indicators),
            objective::Objectives::new(self.objectives, self.levels),
            tie::Order::new(self.tie),
            priorities,
            annotations,
        )
    }

    fn known(&self, terms: &[(column::Id, i64)]) -> bool {
        terms
            .iter()
            .all(|(id, _)| self.columns.get(id.slot()).is_some())
    }
}

/// Errors returned by [`Builder::row`] and [`Builder::add_row`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The row's range is empty over the columns' current sides.
    #[error("a row's range is out of reach of its columns' boxes")]
    Unreachable,
    /// An internal invariant was violated (unknown column or activity overflow).
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

#[cfg(test)]
mod tests {
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::domain;
    use crate::model::{annotation, builder, column, priority, row, tie};

    const CARRIED: usize = 2050;
    const LIFTED: usize = 2049;

    // Without a checked sum the lower side would clip at `i128::MIN` on the first columns and the
    // later positive terms would lift it past the row's upper side, refusing a reachable row.
    #[test]
    fn a_row_whose_activity_passes_i128_is_an_invariant_fault_not_unreachable() {
        let mut builder = builder::Builder::new();
        let low = engine_column::Bounds::new(-engine_column::Bounds::LIMIT, 0).unwrap();
        let high = engine_column::Bounds::new(
            engine_column::Bounds::LIMIT - 1,
            engine_column::Bounds::LIMIT,
        )
        .unwrap();
        let terms: Vec<(column::Id, i64)> = (0..CARRIED)
            .map(|_| low)
            .chain((0..LIFTED).map(|_| high))
            .map(|bounds| {
                let id = builder
                    .column(bounds, column::Integrality::Integer)
                    .unwrap();
                (id, i64::MAX)
            })
            .collect();

        let refused = builder.row(
            terms,
            engine_row::Range::AtMost(0),
            row::Origin::Model(row::Tag::new(0)),
        );

        assert!(matches!(refused, Err(builder::Error::Invariant(_))));
    }

    #[test]
    fn a_row_out_of_reach_of_its_boxes_is_unreachable() {
        let mut builder = builder::Builder::new();
        let unit = engine_column::Bounds::new(0, 1).unwrap();
        let id = builder.column(unit, column::Integrality::Integer).unwrap();

        let refused = builder.row(
            vec![(id, 3)],
            engine_row::Range::AtLeast(4),
            row::Origin::Model(row::Tag::new(0)),
        );
        let kept = builder.row(
            vec![(id, 3)],
            engine_row::Range::AtLeast(3),
            row::Origin::Model(row::Tag::new(1)),
        );

        assert_eq!(refused, Err(builder::Error::Unreachable));
        assert!(kept.is_ok());
    }

    // A rank's amounts are integers, so a tie entry may name only an integer column.
    #[test]
    fn a_tie_entry_on_a_continuous_column_is_refused() {
        let mut builder = builder::Builder::new();
        let unit = engine_column::Bounds::new(0, 1).unwrap();
        let continuous = builder
            .column(unit, column::Integrality::Continuous)
            .unwrap();
        let integer = builder.column(unit, column::Integrality::Integer).unwrap();
        let entry = |id| tie::Entry::new(tie::Coordinate::new(0), id, 1);

        assert!(builder.tie(entry(continuous)).is_err());
        assert!(builder.tie(entry(integer)).is_ok());
    }

    // The tie test bounds a share over the column's box, so an integer column with a free side is
    // refused as well.
    #[test]
    fn a_tie_entry_on_a_column_with_a_free_side_is_refused() {
        let mut builder = builder::Builder::new();
        let free = |lower, upper| {
            column::Column::sided(lower, upper, column::Integrality::Integer).unwrap()
        };
        let below = builder
            .sided(free(column::Side::Free, column::Side::Finite(3)))
            .unwrap();
        let above = builder
            .sided(free(column::Side::Finite(0), column::Side::Free))
            .unwrap();
        let boxed = builder
            .sided(free(column::Side::Finite(0), column::Side::Finite(3)))
            .unwrap();
        let entry = |id| tie::Entry::new(tie::Coordinate::new(0), id, 1);

        assert!(builder.tie(entry(below)).is_err());
        assert!(builder.tie(entry(above)).is_err());
        assert!(builder.tie(entry(boxed)).is_ok());
    }

    // Without an order given, the classes are read from the patterns: a binary heading a bound or
    // cover outside every covering row first, then the integer columns of the covering rows and of
    // a choice over them, then the owned columns with the indicators before them; a continuous
    // column and an integer one in none of these get none. With no annotations there is no order.
    #[test]
    fn the_order_is_read_from_the_patterns_when_none_is_given() {
        let unit = engine_column::Bounds::new(0, 1).unwrap();
        let wide = engine_column::Bounds::new(0, 4).unwrap();
        let build = |annotated: bool| {
            let mut builder = builder::Builder::new();
            let mut column = |bounds, integrality| builder.column(bounds, integrality).unwrap();
            let owned = column(wide, column::Integrality::Integer);
            let other = column(wide, column::Integrality::Integer);
            let chosen = column(unit, column::Integrality::Integer);
            let escape = column(unit, column::Integrality::Integer);
            let head = column(unit, column::Integrality::Integer);
            let flow = column(wide, column::Integrality::Continuous);
            let loose = column(wide, column::Integrality::Integer);
            let rows = [
                (
                    vec![(owned, 1), (other, 1), (chosen, -2)],
                    engine_row::Range::Equal(0),
                ),
                (vec![(chosen, 1), (escape, 1)], engine_row::Range::Equal(1)),
                (vec![(other, 1), (head, -4)], engine_row::Range::AtMost(0)),
                (vec![(flow, 1), (loose, 1)], engine_row::Range::AtMost(3)),
            ];
            for (terms, range) in rows {
                builder
                    .row(terms, range, row::Origin::Model(row::Tag::new(0)))
                    .unwrap();
            }
            if annotated {
                builder
                    .annotate(
                        annotation::Key::ENTITY_OWNER,
                        annotation::Target::Columns,
                        vec![Some(0), None, None, None, None, None, None],
                    )
                    .unwrap();
                builder
                    .annotate(
                        annotation::Key::COVER_SET,
                        annotation::Target::Rows,
                        vec![Some(0), None, None, None],
                    )
                    .unwrap();
            }
            builder.build()
        };

        let annotated = build(true);
        let classes: Vec<Option<u32>> = annotated
            .priorities()
            .classes()
            .iter()
            .map(|listed| listed.map(priority::Class::get))
            .collect();

        assert_eq!(
            classes,
            vec![Some(2), Some(1), Some(1), Some(1), Some(0), None, None]
        );
        assert_eq!(
            annotated.priorities().indicators(),
            Some(priority::Class::new(2))
        );
        assert!(build(false).priorities().classes().is_empty());
        assert_eq!(build(false).priorities().indicators(), None);
    }

    // A record is taken only with a row that says what it says and no more: a row already added,
    // `forced + U * literal <= U` over an integer literal on [0, 1], with U at least the forced
    // column's upper bound, which is positive. Every other row would give the record a meaning the
    // rows do not have.
    #[test]
    fn an_indicator_record_is_taken_only_with_the_row_that_states_it() {
        let mut built = builder::Builder::new();
        let unit = engine_column::Bounds::new(0, 1).unwrap();
        let wide = engine_column::Bounds::new(-3, 5).unwrap();
        let shut = engine_column::Bounds::new(-2, 0).unwrap();
        let mut column = |bounds, kind| built.column(bounds, kind).unwrap();
        let literal = column(unit, column::Integrality::Integer);
        let forced = column(wide, column::Integrality::Continuous);
        let general = column(wide, column::Integrality::Integer);
        let relaxed = column(unit, column::Integrality::Continuous);
        let closed = column(shut, column::Integrality::Continuous);
        let two = column(
            engine_column::Bounds::new(0, 2).unwrap(),
            column::Integrality::Integer,
        );
        let mut row = |terms: Vec<(column::Id, i64)>, range| {
            built
                .row(terms, range, row::Origin::Model(row::Tag::new(0)))
                .unwrap()
        };
        let exact = row(
            vec![(literal, 5), (forced, 1)],
            engine_row::Range::AtMost(5),
        );
        let wider = row(
            vec![(forced, 1), (literal, 7)],
            engine_row::Range::AtMost(7),
        );
        let integer = row(
            vec![(literal, 5), (general, 1)],
            engine_row::Range::AtMost(5),
        );
        let refusals = [
            (
                literal,
                forced,
                row(
                    vec![(literal, 4), (forced, 1)],
                    engine_row::Range::AtMost(4),
                ),
            ),
            (
                literal,
                forced,
                row(
                    vec![(literal, 5), (forced, 1)],
                    engine_row::Range::AtMost(6),
                ),
            ),
            (
                literal,
                forced,
                row(
                    vec![(literal, 5), (forced, 2)],
                    engine_row::Range::AtMost(5),
                ),
            ),
            (
                literal,
                forced,
                row(
                    vec![(literal, 5), (forced, 1)],
                    engine_row::Range::AtLeast(0),
                ),
            ),
            (
                literal,
                forced,
                row(vec![(literal, 5), (forced, 1)], engine_row::Range::Equal(5)),
            ),
            (
                literal,
                forced,
                row(
                    vec![(literal, 5), (forced, 1), (general, 1)],
                    engine_row::Range::AtMost(5),
                ),
            ),
            (
                literal,
                forced,
                row(vec![(forced, 1)], engine_row::Range::AtMost(5)),
            ),
            (
                two,
                forced,
                row(vec![(forced, 1), (two, 5)], engine_row::Range::AtMost(5)),
            ),
            (
                relaxed,
                forced,
                row(
                    vec![(forced, 1), (relaxed, 5)],
                    engine_row::Range::AtMost(5),
                ),
            ),
            (
                literal,
                closed,
                row(
                    vec![(literal, 1), (closed, 1)],
                    engine_row::Range::AtMost(1),
                ),
            ),
            (literal, forced, row::Id::new(99)),
            (forced, literal, exact),
            (literal, general, exact),
            (literal, literal, exact),
        ];

        let refused: Vec<bool> = refusals
            .iter()
            .map(|(literal, forced, row)| built.clone().indicator(*literal, *forced, *row).is_err())
            .collect();
        built.indicator(literal, forced, exact).unwrap();
        built.indicator(literal, forced, wider).unwrap();
        built.indicator(literal, general, integer).unwrap();
        let problem = built.build();

        assert_eq!(refused, vec![true; refusals.len()]);
        let records: Vec<(column::Id, column::Id, row::Id)> = problem
            .indicators()
            .records()
            .iter()
            .map(|record| (record.literal(), record.forced(), record.row()))
            .collect();
        assert_eq!(
            records,
            vec![
                (literal, forced, exact),
                (literal, forced, wider),
                (literal, general, integer)
            ]
        );
    }

    // What makes a record's row safe to add: over every point of the boxes, the row holds exactly
    // where the rule "the literal at one holds the column at zero or below" does.
    #[test]
    fn a_records_row_admits_exactly_the_points_its_rule_admits() {
        for (lower, upper, slack) in (-3_i64..=1)
            .flat_map(|lower| (1_i64..=4).map(move |upper| (lower, upper)))
            .flat_map(|(lower, upper)| (0_i64..=2).map(move |slack| (lower, upper, slack)))
        {
            let scale = upper + slack;
            let mut built = builder::Builder::new();
            let literal = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let forced = built
                .column(
                    engine_column::Bounds::new(lower, upper).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let row = built
                .row(
                    vec![(forced, 1), (literal, scale)],
                    engine_row::Range::AtMost(scale),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built.indicator(literal, forced, row).unwrap();

            for (open, value) in
                (0_i64..=1).flat_map(|open| (lower..=upper).map(move |v| (open, v)))
            {
                let stated = value + scale * open <= scale;
                let ruled = open < 1 || value <= 0;
                assert_eq!(stated, ruled, "{lower} {upper} {scale} {open} {value}");
            }
        }
    }

    #[test]
    fn add_column_and_add_row_build_problems_without_simplex_types() {
        let mut built = builder::Builder::new();
        let x = built.add_column(column::Column::binary().unwrap()).unwrap();
        let y = built
            .add_column(column::Column::fixed(2, column::Integrality::Integer).unwrap())
            .unwrap();
        let origin = row::Origin::Model(row::Tag::new(0));

        let kept = built.add_row(row::Row::between(vec![(x, 1), (y, 1)], 2, 3, origin).unwrap());
        let unreachable = built.add_row(row::Row::at_least(vec![(x, 1), (y, 1)], 4, origin));
        let unknown = built.add_row(row::Row::equal(vec![(column::Id::new(9), 1)], 0, origin));

        assert!(kept.is_ok());
        assert_eq!(unreachable, Err(builder::Error::Unreachable));
        assert!(matches!(unknown, Err(builder::Error::Invariant(_))));

        let problem = built.build();
        assert_eq!(problem.columns().len(), 2);
        assert_eq!(problem.rows().len(), 1);
        assert_eq!(
            problem.rows().get(row::Id::new(0)).unwrap().bounds(),
            (Some(2), Some(3))
        );
    }

    #[test]
    fn column_domain_and_row_domain_match_engine_counterparts() {
        let mut built = builder::Builder::new();
        let x = built
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column_domain(
                domain::Bounds::fixed(2).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let origin = row::Origin::Model(row::Tag::new(1));

        let ok = built.row_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::between(2, 3).unwrap(),
            origin,
        );
        let unreachable = built.row_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(4), origin);
        let unknown = built.row_domain(
            vec![(column::Id::new(9), 1)],
            domain::Range::Equal(0),
            origin,
        );

        assert!(ok.is_ok());
        assert_eq!(unreachable, Err(builder::Error::Unreachable));
        assert!(matches!(unknown, Err(builder::Error::Invariant(_))));

        let problem = built.build();
        assert_eq!(
            problem.columns().get(x).unwrap().domain_bounds(),
            domain::Bounds::new(0, 1).unwrap()
        );
        assert_eq!(
            problem.rows().get(row::Id::new(0)).unwrap().domain_range(),
            domain::Range::between(2, 3).unwrap()
        );
    }
}
