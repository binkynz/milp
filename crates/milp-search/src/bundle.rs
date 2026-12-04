//! Checksummed deterministic replay bundles (`Bundle<C, S>`), SHA-256 digests, and serialized
//! problem snapshots ([`problem`]).

pub mod problem {
    //! Canonical serialized representation of [`milp_core::model::problem::MipProblem`] for replay bundles.

    mod codec {
        //! Convert between live `MipProblem` values and canonical written forms while checking every column, row, objective, level, and tie reference before rebuilding.

        use milp_core::model::{
            annotation as model_annotation, column as core_column, indicator as core_indicator,
            objective as core_objective, problem, row as core_row, tie as core_tie,
        };

        use crate::bundle;
        use crate::bundle::problem as form;

        impl form::Problem {
            /// Serializes `problem` into a written snapshot, returning `None` if it contains unbounded
            /// column sides or lazy constraint families.
            pub fn of(problem: &problem::MipProblem) -> Option<form::Problem> {
                if !problem.families().is_empty() {
                    return None;
                }

                Some(form::Problem {
                    columns: problem
                        .columns()
                        .iter()
                        .map(|(_, listed)| form::Column::of(listed))
                        .collect::<Option<Vec<form::Column>>>()?,
                    rows: problem
                        .rows()
                        .iter()
                        .map(|(_, listed)| form::Row::of(listed))
                        .collect(),
                    indicators: problem
                        .indicators()
                        .records()
                        .iter()
                        .map(form::Indicator::of)
                        .collect(),
                    objectives: problem
                        .objectives()
                        .objectives()
                        .iter()
                        .map(form::Objective::of)
                        .collect(),
                    levels: problem
                        .objectives()
                        .levels()
                        .map(|(_, listed)| form::Level::of(listed))
                        .collect(),
                    tie: problem
                        .tie()
                        .entries()
                        .iter()
                        .map(form::Entry::of)
                        .collect(),
                    priorities: form::Priority::of(problem.priorities()),
                    annotations: problem
                        .annotations()
                        .entries()
                        .iter()
                        .map(form::Annotation::of)
                        .collect(),
                })
            }

            /// Validates all cross-references and rebuilds a [`problem::MipProblem`].
            pub fn rebuild(&self) -> Result<problem::MipProblem, form::Error> {
                self.references()?;
                let columns = self
                    .columns
                    .iter()
                    .map(form::Column::rebuild)
                    .collect::<Result<Vec<_>, _>>()?;
                let rows = self
                    .rows
                    .iter()
                    .map(form::Row::rebuild)
                    .collect::<Result<Vec<_>, _>>()?;
                let annotations = self
                    .annotations
                    .iter()
                    .map(form::Annotation::rebuild)
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(problem::MipProblem::new(
                    core_column::Columns::new(columns),
                    core_row::Rows::new(rows),
                    core_indicator::Indicators::new(
                        self.indicators
                            .iter()
                            .map(form::Indicator::rebuild)
                            .collect(),
                    ),
                    core_objective::Objectives::new(
                        self.objectives
                            .iter()
                            .map(form::Objective::rebuild)
                            .collect(),
                        self.levels.iter().map(form::Level::rebuild).collect(),
                    ),
                    core_tie::Order::new(self.tie.iter().map(form::Entry::rebuild).collect()),
                    self.priorities.rebuild(),
                    model_annotation::Annotations::new(annotations),
                ))
            }

            /// Returns the compact canonical JSON bytes hashed by [`Self::digest`].
            pub fn canonical(&self) -> Result<Vec<u8>, serde_json::Error> {
                serde_json::to_vec(self)
            }

            /// Computes the canonical SHA-256 digest of `self`.
            pub fn digest(&self) -> Result<bundle::Checksum, serde_json::Error> {
                bundle::Checksum::written(self)
            }

            fn references(&self) -> Result<(), form::Error> {
                let column =
                    |slot: u32| usize::try_from(slot).is_ok_and(|at| at < self.columns.len());
                let level =
                    |slot: u32| usize::try_from(slot).is_ok_and(|at| at < self.levels.len());
                let held = |terms: &[(u32, i64)]| terms.iter().all(|(slot, _)| column(*slot));
                let dangling = |part: &'static str, at: usize| form::Error::Dangling { part, at };

                if let Some(at) = self.rows.iter().position(|row| {
                    !held(&row.terms)
                        || matches!(row.origin, form::Origin::Level(slot) if !level(slot))
                }) {
                    return Err(dangling("row", at));
                }
                if let Some(at) = self
                    .objectives
                    .iter()
                    .position(|objective| !held(&objective.terms))
                {
                    return Err(dangling("objective", at));
                }
                if let Some(at) = self.indicators.iter().position(|indicator| {
                    let row =
                        usize::try_from(indicator.row).is_ok_and(|slot| slot < self.rows.len());
                    !column(indicator.literal) || !column(indicator.forced) || !row
                }) {
                    return Err(dangling("indicator", at));
                }
                if let Some(at) = self.levels.iter().position(|listed| {
                    let objective = usize::try_from(listed.objective)
                        .is_ok_and(|slot| slot < self.objectives.len());
                    let row = listed.row.is_none_or(|slot| {
                        usize::try_from(slot).is_ok_and(|slot| slot < self.rows.len())
                    });
                    !objective || !row
                }) {
                    return Err(dangling("level", at));
                }
                if let Some(at) = self.tie.iter().position(|entry| !column(entry.column)) {
                    return Err(dangling("tie entry", at));
                }
                let integer = |slot: u32| {
                    usize::try_from(slot)
                        .ok()
                        .and_then(|at| self.columns.get(at))
                        .is_some_and(|listed| listed.integrality == form::Integrality::Integer)
                };
                if let Some(at) = self.tie.iter().position(|entry| !integer(entry.column)) {
                    return Err(form::Error::Continuous { at });
                }

                Ok(())
            }
        }
    }
    pub mod rule {
        //! Written representation of [`milp_core::model::level::Rule`].

        use serde::{Deserialize, Serialize};

        use milp_core::model::level;

        use crate::report;

        /// Serialized holding rule applied after a level finishes.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Rule {
            /// Hold the finished level at its exact optimal value.
            Exact,
            /// Hold within a relative rational tolerance `numerator / denominator`.
            Tolerance {
                /// Tolerance numerator.
                numerator: u32,
                /// Tolerance denominator.
                denominator: u32,
            },
            /// Hold within an exact absolute allowance `amount`.
            Absolute {
                /// Exact non-negative allowance serialized as a decimal string.
                amount: report::Exact,
            },
        }

        impl Rule {
            /// Converts a runtime level holding rule to its written form.
            pub fn of(rule: level::Rule) -> Rule {
                match rule {
                    level::Rule::Exact => Rule::Exact,
                    level::Rule::Tolerance {
                        numerator,
                        denominator,
                    } => Rule::Tolerance {
                        numerator,
                        denominator,
                    },
                    level::Rule::Absolute { amount } => Rule::Absolute {
                        amount: report::Exact::new(amount),
                    },
                }
            }

            /// Rebuilds a runtime level holding rule.
            pub fn rebuild(self) -> level::Rule {
                match self {
                    Rule::Exact => level::Rule::Exact,
                    Rule::Tolerance {
                        numerator,
                        denominator,
                    } => level::Rule::Tolerance {
                        numerator,
                        denominator,
                    },
                    Rule::Absolute { amount } => level::Rule::Absolute {
                        amount: amount.get(),
                    },
                }
            }
        }

        #[cfg(test)]
        mod tests {
            use milp_core::model::level;

            use crate::bundle::problem::rule as form;

            // The written forms of the rules that came before the absolute one stay byte for byte as they
            // were, and an absolute amount past i64 is written as a decimal string and read back equal.
            #[test]
            fn each_rule_is_written_under_its_name_and_reads_back_equal() {
                let cases = [
                    (level::Rule::Exact, r#""exact""#.to_string()),
                    (
                        level::Rule::Tolerance {
                            numerator: 1,
                            denominator: 20,
                        },
                        r#"{"tolerance":{"numerator":1,"denominator":20}}"#.to_string(),
                    ),
                    (
                        level::Rule::Absolute {
                            amount: i128::from(i64::MAX) * 3,
                        },
                        r#"{"absolute":{"amount":"27670116110564327421"}}"#.to_string(),
                    ),
                ];

                for (original, json) in cases {
                    let written = serde_json::to_string(&form::Rule::of(original)).unwrap();
                    let read: form::Rule = serde_json::from_str(&written).unwrap();

                    assert_eq!(written, json);
                    assert_eq!(read.rebuild(), original);
                }
            }
        }
    }
    pub(crate) mod written {
        //! Write a problem's canonical form straight from the problem, each part built only as it is written, because a digest reads the form once and building the whole owned copy first doubled its memory and copies.

        use serde::ser::SerializeStruct as _;
        use serde::{Serialize, Serializer, ser};

        use milp_core::model::problem;

        use crate::bundle::problem as form;

        // A problem written as its owned form (`problem::Problem`) writes it: the same fields in the same
        // order, each element made by the same `of` and written as it is made, so the bytes are the same.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Written<'p> {
            problem: &'p problem::MipProblem,
        }

        impl<'p> Written<'p> {
            pub(crate) fn of(problem: &'p problem::MipProblem) -> Written<'p> {
                Written { problem }
            }
        }

        impl Serialize for Written<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut form = serializer.serialize_struct("Problem", 8)?;
                form.serialize_field("columns", &Part::Columns(self.problem))?;
                form.serialize_field("rows", &Part::Rows(self.problem))?;
                form.serialize_field("indicators", &Part::Indicators(self.problem))?;
                form.serialize_field("objectives", &Part::Objectives(self.problem))?;
                form.serialize_field("levels", &Part::Levels(self.problem))?;
                form.serialize_field("tie", &Part::Tie(self.problem))?;
                form.serialize_field("priorities", &Part::Priorities(self.problem))?;
                form.serialize_field("annotations", &Part::Annotations(self.problem))?;

                form.end()
            }
        }

        // One field of a problem's canonical form, written from the problem: a list writes each
        // element as its part's `of` makes it, in the problem's order, and the branching order writes
        // whole.
        #[derive(Clone, Copy, Debug)]
        enum Part<'p> {
            Columns(&'p problem::MipProblem),
            Rows(&'p problem::MipProblem),
            Indicators(&'p problem::MipProblem),
            Objectives(&'p problem::MipProblem),
            Levels(&'p problem::MipProblem),
            Tie(&'p problem::MipProblem),
            Priorities(&'p problem::MipProblem),
            Annotations(&'p problem::MipProblem),
        }

        impl Serialize for Part<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                match self {
                    // A column with a free side has no written form; past this check every column has.
                    Part::Columns(problem) if !problem.boxed() => {
                        Err(ser::Error::custom("a column has a free side"))
                    }
                    Part::Columns(problem) => serializer.collect_seq(
                        problem
                            .columns()
                            .iter()
                            .filter_map(|(_, listed)| form::Column::of(listed)),
                    ),
                    Part::Rows(problem) => serializer.collect_seq(
                        problem
                            .rows()
                            .iter()
                            .map(|(_, listed)| form::Row::of(listed)),
                    ),
                    Part::Indicators(problem) => serializer.collect_seq(
                        problem
                            .indicators()
                            .records()
                            .iter()
                            .map(form::Indicator::of),
                    ),
                    Part::Objectives(problem) => serializer.collect_seq(
                        problem
                            .objectives()
                            .objectives()
                            .iter()
                            .map(form::Objective::of),
                    ),
                    Part::Levels(problem) => serializer.collect_seq(
                        problem
                            .objectives()
                            .levels()
                            .map(|(_, listed)| form::Level::of(listed)),
                    ),
                    Part::Tie(problem) => {
                        serializer.collect_seq(problem.tie().entries().iter().map(form::Entry::of))
                    }
                    Part::Priorities(problem) => {
                        form::Priority::of(problem.priorities()).serialize(serializer)
                    }
                    Part::Annotations(problem) => serializer.collect_seq(
                        problem
                            .annotations()
                            .entries()
                            .iter()
                            .map(form::Annotation::of),
                    ),
                }
            }
        }
    }

    use serde::{Deserialize, Deserializer, Serialize};

    use milp_core::model::{
        annotation as core_annotation, column as core_column, indicator as core_indicator,
        level as core_level, objective as core_objective, priority as core_priority,
        row as core_row, tie as core_tie,
    };
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::report;

    /// Canonical serialized snapshot of a [`milp_core::model::problem::MipProblem`].
    ///
    /// Fields serialize in declaration order with no maps so the SHA-256 digest of its compact JSON
    /// depends solely on the problem contents.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Problem {
        /// Columns in canonical ID order.
        pub columns: Vec<Column>,
        /// Linear constraint rows in canonical ID order.
        pub rows: Vec<Row>,
        /// Indicator records.
        pub indicators: Vec<Indicator>,
        /// Linear objectives in canonical ID order.
        pub objectives: Vec<Objective>,
        /// Lexicographic objective levels.
        pub levels: Vec<Level>,
        /// Canonical tie-break order entries.
        pub tie: Vec<Entry>,
        /// Branching priority classes.
        pub priorities: Priority,
        /// Structural annotations attached to columns or rows.
        pub annotations: Vec<Annotation>,
    }

    /// Serialized annotation entry.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Annotation {
        /// Declared annotation key name.
        pub key: String,
        /// Target entity class (`columns` or `rows`).
        pub target: Target,
        /// Optional tag value per entity slot.
        pub values: Vec<Option<u32>>,
    }

    impl Annotation {
        /// Converts a runtime annotation entry to its written form.
        pub fn of(entry: &core_annotation::Entry) -> Annotation {
            Annotation {
                key: entry.key().name().to_string(),
                target: Target::of(entry.target()),
                values: entry.values().to_vec(),
            }
        }

        /// Rebuilds a runtime annotation entry, failing with [`Error::Key`] on unknown key names.
        pub fn rebuild(&self) -> Result<core_annotation::Entry, Error> {
            let key = core_annotation::Key::named(&self.key).ok_or_else(|| Error::Key {
                name: self.key.clone(),
            })?;

            Ok(core_annotation::Entry::new(
                key,
                self.target.rebuild(),
                self.values.clone(),
            ))
        }
    }

    /// Serialized finite-bounded column.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Column {
        /// Inclusive lower bound.
        pub lower: i64,
        /// Inclusive upper bound.
        pub upper: i64,
        /// Variable integrality.
        pub integrality: Integrality,
    }

    impl Column {
        /// Converts a finite-bounded runtime column to its written form, returning `None` if unbounded.
        pub fn of(column: &core_column::Column) -> Option<Column> {
            let bounds = column.finite()?;

            Some(Column {
                lower: bounds.lower(),
                upper: bounds.upper(),
                integrality: Integrality::of(column.integrality()),
            })
        }

        /// Rebuilds a runtime column, failing with [`Error::Bounds`] if `lower > upper`.
        pub fn rebuild(&self) -> Result<core_column::Column, Error> {
            Ok(core_column::Column::new(
                engine_column::Bounds::new(self.lower, self.upper)?,
                self.integrality.rebuild(),
            ))
        }
    }

    /// Serialized tie-break order entry.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Entry {
        /// Tie coordinate index.
        pub coordinate: u32,
        /// Column ID contributing to the tie coordinate.
        pub column: u32,
        /// Integer scale weight.
        pub scale: i64,
    }

    impl Entry {
        /// Converts a runtime tie entry to its written form.
        pub fn of(entry: &core_tie::Entry) -> Entry {
            Entry {
                coordinate: entry.coordinate().get(),
                column: entry.column().get(),
                scale: entry.scale(),
            }
        }

        /// Rebuilds a runtime tie entry.
        pub fn rebuild(&self) -> core_tie::Entry {
            core_tie::Entry::new(
                core_tie::Coordinate::new(self.coordinate),
                core_column::Id::new(self.column),
                self.scale,
            )
        }
    }

    /// Serialized indicator constraint record.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Indicator {
        /// Binary literal column ID.
        pub literal: u32,
        /// Forced column ID.
        pub forced: u32,
        /// Backing linear row ID.
        pub row: u32,
    }

    impl Indicator {
        /// Converts a runtime indicator record to its written form.
        pub fn of(indicator: &core_indicator::Indicator) -> Indicator {
            Indicator {
                literal: indicator.literal().get(),
                forced: indicator.forced().get(),
                row: indicator.row().get(),
            }
        }

        /// Rebuilds a runtime indicator record.
        pub fn rebuild(&self) -> core_indicator::Indicator {
            core_indicator::Indicator::new(
                core_column::Id::new(self.literal),
                core_column::Id::new(self.forced),
                core_row::Id::new(self.row),
            )
        }
    }

    /// Serialized lexicographic objective level.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Level {
        /// Objective ID minimized at this level.
        pub objective: u32,
        /// Exact constant offset added to the objective.
        pub offset: report::Exact,
        /// Optional exact objective grid spacing.
        #[serde(deserialize_with = "Level::written")]
        pub grid: Option<report::Exact>,
        /// Holding rule applied once the level finishes.
        pub rule: rule::Rule,
        /// Optional pre-allocated row ID enforcing the held limit.
        pub row: Option<u32>,
        /// Whether later levels follow this one.
        pub position: Position,
    }

    impl Level {
        /// Converts a runtime level to its written form.
        pub fn of(level: &core_level::Level) -> Level {
            Level {
                objective: level.objective().get(),
                offset: report::Exact::new(level.offset()),
                grid: level.grid().map(report::Exact::new),
                rule: rule::Rule::of(level.rule()),
                row: level.row().map(core_row::Id::get),
                position: Position::of(level.position()),
            }
        }

        /// Rebuilds a runtime level.
        pub fn rebuild(&self) -> core_level::Level {
            core_level::Level::new(
                core_objective::Id::new(self.objective),
                self.offset.get(),
                self.grid.map(report::Exact::get),
                self.rule.rebuild(),
                self.row.map(core_row::Id::new),
                self.position.rebuild(),
            )
        }

        fn written<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<report::Exact>, D::Error> {
            Option::<report::Exact>::deserialize(deserializer)
        }
    }

    /// Serialized linear objective terms `(column, coefficient)` (minimized).
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Objective {
        /// Ordered `(column_id, cost)` pairs.
        pub terms: Vec<(u32, i64)>,
    }

    impl Objective {
        /// Converts a runtime objective to its written form.
        pub fn of(objective: &core_objective::Objective) -> Objective {
            Objective {
                terms: objective
                    .terms()
                    .iter()
                    .map(|(column, value)| (column.get(), *value))
                    .collect(),
            }
        }

        /// Rebuilds a runtime objective.
        pub fn rebuild(&self) -> core_objective::Objective {
            core_objective::Objective::new(
                self.terms
                    .iter()
                    .map(|(column, value)| (core_column::Id::new(*column), *value))
                    .collect(),
            )
        }
    }

    /// Serialized column branching priority order.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Priority {
        /// Optional priority class per column slot.
        pub classes: Vec<Option<u32>>,
        /// Optional priority class threshold for set indicator literals.
        pub indicators: Option<u32>,
    }

    impl Priority {
        /// Converts a runtime priority order to its written form.
        pub fn of(order: &core_priority::Order) -> Priority {
            Priority {
                classes: order
                    .classes()
                    .iter()
                    .map(|listed| listed.map(core_priority::Class::get))
                    .collect(),
                indicators: order.indicators().map(core_priority::Class::get),
            }
        }

        /// Rebuilds a runtime priority order.
        pub fn rebuild(&self) -> core_priority::Order {
            core_priority::Order::new(
                self.classes
                    .iter()
                    .map(|listed| listed.map(core_priority::Class::new))
                    .collect(),
                self.indicators.map(core_priority::Class::new),
            )
        }
    }

    /// Serialized linear constraint row.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Row {
        /// Ordered `(column_id, coefficient)` terms.
        pub terms: Vec<(u32, i64)>,
        /// Row right-hand-side range.
        pub range: Range,
        /// Row origin tag (model constraint or held level).
        pub origin: Origin,
    }

    impl Row {
        /// Converts a runtime row to its written form.
        pub fn of(row: &core_row::Row) -> Row {
            Row {
                terms: row
                    .terms()
                    .iter()
                    .map(|(column, value)| (column.get(), *value))
                    .collect(),
                range: Range::of(row.range()),
                origin: Origin::of(row.origin()),
            }
        }

        /// Rebuilds a runtime row, failing with [`Error::Range`] on invalid range bounds.
        pub fn rebuild(&self) -> Result<core_row::Row, Error> {
            Ok(core_row::Row::new(
                self.terms
                    .iter()
                    .map(|(column, value)| (core_column::Id::new(*column), *value))
                    .collect(),
                self.range.rebuild()?,
                self.origin.rebuild(),
            ))
        }
    }

    /// Serialized column integrality.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Integrality {
        /// Integer-valued variable.
        Integer,
        /// Continuous variable.
        Continuous,
    }

    impl Integrality {
        /// Converts runtime column integrality to its written form.
        pub fn of(integrality: core_column::Integrality) -> Integrality {
            match integrality {
                core_column::Integrality::Integer => Integrality::Integer,
                core_column::Integrality::Continuous => Integrality::Continuous,
            }
        }

        /// Rebuilds runtime column integrality.
        pub fn rebuild(self) -> core_column::Integrality {
            match self {
                Integrality::Integer => core_column::Integrality::Integer,
                Integrality::Continuous => core_column::Integrality::Continuous,
            }
        }
    }

    /// Serialized row origin tag.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Origin {
        /// Model constraint identified by an opaque caller tag.
        Model(u32),
        /// Row holding the objective limit of the given level ID.
        Level(u32),
    }

    impl Origin {
        /// Converts runtime row origin to its written form.
        pub fn of(origin: core_row::Origin) -> Origin {
            match origin {
                core_row::Origin::Model(tag) => Origin::Model(tag.get()),
                core_row::Origin::Level(level) => Origin::Level(level.get()),
            }
        }

        /// Rebuilds runtime row origin.
        pub fn rebuild(self) -> core_row::Origin {
            match self {
                Origin::Model(tag) => core_row::Origin::Model(core_row::Tag::new(tag)),
                Origin::Level(level) => core_row::Origin::Level(core_level::Id::new(level)),
            }
        }
    }

    /// Serialized level position within the lexicographic hierarchy.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Position {
        /// Earlier level followed by subsequent levels.
        Earlier,
        /// Final level in the lexicographic hierarchy.
        Last,
    }

    impl Position {
        /// Converts runtime level position to its written form.
        pub fn of(position: core_level::Position) -> Position {
            match position {
                core_level::Position::Earlier => Position::Earlier,
                core_level::Position::Last => Position::Last,
            }
        }

        /// Rebuilds runtime level position.
        pub fn rebuild(self) -> core_level::Position {
            match self {
                Position::Earlier => core_level::Position::Earlier,
                Position::Last => core_level::Position::Last,
            }
        }
    }

    /// Serialized constraint row range.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Range {
        /// Exact equality (`= rhs`).
        Equal(i64),
        /// Lower-bounded inequality (`>= rhs`).
        AtLeast(i64),
        /// Upper-bounded inequality (`<= rhs`).
        AtMost(i64),
        /// Ranged inequality (`lower <= activity <= upper`).
        Between {
            /// Inclusive lower bound.
            lower: i64,
            /// Inclusive upper bound.
            upper: i64,
        },
    }

    impl Range {
        /// Converts runtime row range to its written form.
        pub fn of(range: engine_row::Range) -> Range {
            match range {
                engine_row::Range::Equal(value) => Range::Equal(value),
                engine_row::Range::AtLeast(value) => Range::AtLeast(value),
                engine_row::Range::AtMost(value) => Range::AtMost(value),
                engine_row::Range::Between(between) => Range::Between {
                    lower: between.lower(),
                    upper: between.upper(),
                },
            }
        }

        /// Rebuilds runtime row range, failing with [`Error::Range`] when `lower > upper`.
        pub fn rebuild(self) -> Result<engine_row::Range, Error> {
            Ok(match self {
                Range::Equal(value) => engine_row::Range::Equal(value),
                Range::AtLeast(value) => engine_row::Range::AtLeast(value),
                Range::AtMost(value) => engine_row::Range::AtMost(value),
                Range::Between { lower, upper } => engine_row::Range::between(lower, upper)?,
            })
        }
    }

    /// Serialized annotation target entity class.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Target {
        /// Annotation values align with problem columns.
        Columns,
        /// Annotation values align with problem rows.
        Rows,
    }

    impl Target {
        /// Converts runtime annotation target to its written form.
        pub fn of(target: core_annotation::Target) -> Target {
            match target {
                core_annotation::Target::Columns => Target::Columns,
                core_annotation::Target::Rows => Target::Rows,
            }
        }

        /// Rebuilds runtime annotation target.
        pub fn rebuild(self) -> core_annotation::Target {
            match self {
                Target::Columns => core_annotation::Target::Columns,
                Target::Rows => core_annotation::Target::Rows,
            }
        }
    }

    /// Errors returned when rebuilding a [`milp_core::model::problem::MipProblem`] from a written [`Problem`].
    #[non_exhaustive]
    #[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// A row, objective, indicator, level, or tie entry references an out-of-range ID.
        #[error("{part} {at} names a column, row, objective or level the problem does not hold")]
        Dangling {
            /// Section name containing the dangling reference.
            part: &'static str,
            /// Zero-based index of the offending entry.
            at: usize,
        },
        /// A tie entry references a continuous column.
        #[error("tie entry {at} names a column that is not integer")]
        Continuous {
            /// Zero-based index of the offending tie entry.
            at: usize,
        },
        /// Column bounds failed validation.
        #[error("a column's box is refused: {0}")]
        Bounds(#[from] engine_column::BoundsError),
        /// Row range bounds failed validation.
        #[error("a row's range is refused: {0}")]
        Range(#[from] engine_row::BetweenError),
        /// Annotation key name is not a declared annotation key.
        #[error("`{name}` is not a declared annotation key")]
        Key {
            /// Unrecognized annotation key name.
            name: String,
        },
    }

    #[cfg(test)]
    mod tests {
        use milp_core::model::column as core_column;
        use milp_core::model::{
            annotation, indicator, level, objective, priority, problem, row, tie,
        };
        use milp_simplex::{column, row as engine_row};

        use crate::bundle;
        use crate::bundle::problem as form;
        use crate::bundle::problem::written;

        // A problem with every part filled: both integralities, every kind of range and origin, an
        // indicator, two levels with offsets past i64 and a tolerance, a tie order, a branching order
        // longer than the columns, and both annotation keys.
        fn problem() -> problem::MipProblem {
            let column = |lower, upper, integrality| {
                milp_core::model::column::Column::new(
                    column::Bounds::new(lower, upper).unwrap(),
                    integrality,
                )
            };
            let terms = |listed: &[(u32, i64)]| {
                listed
                    .iter()
                    .map(|(slot, value)| (core_column::Id::new(*slot), *value))
                    .collect::<Vec<_>>()
            };

            problem::MipProblem::new(
                core_column::Columns::new(vec![
                    column(0, 1, core_column::Integrality::Integer),
                    column(-3, 7, core_column::Integrality::Integer),
                    column(0, 1 << 40, core_column::Integrality::Continuous),
                ]),
                row::Rows::new(vec![
                    row::Row::new(
                        terms(&[(0, 2), (1, -1)]),
                        engine_row::Range::AtMost(5),
                        row::Origin::Model(row::Tag::new(3)),
                    ),
                    row::Row::new(
                        terms(&[(1, 1), (2, 4)]),
                        engine_row::Range::between(-2, 9).unwrap(),
                        row::Origin::Model(row::Tag::new(0)),
                    ),
                    row::Row::new(
                        terms(&[(0, 1)]),
                        engine_row::Range::AtLeast(0),
                        row::Origin::Level(level::Id::new(0)),
                    ),
                    row::Row::new(
                        terms(&[(2, 1)]),
                        engine_row::Range::Equal(4),
                        row::Origin::Model(row::Tag::new(u32::MAX)),
                    ),
                ]),
                indicator::Indicators::new(vec![indicator::Indicator::new(
                    core_column::Id::new(0),
                    core_column::Id::new(2),
                    row::Id::new(1),
                )]),
                objective::Objectives::new(
                    vec![
                        objective::Objective::new(terms(&[(0, -4), (2, 1)])),
                        objective::Objective::new(terms(&[(1, 3)])),
                    ],
                    vec![
                        level::Level::new(
                            objective::Id::new(0),
                            i128::from(i64::MAX) * 3,
                            Some(7),
                            level::Rule::Tolerance {
                                numerator: 1,
                                denominator: 20,
                            },
                            Some(milp_core::model::row::Id::new(2)),
                            level::Position::Earlier,
                        ),
                        level::Level::new(
                            objective::Id::new(1),
                            i128::MIN,
                            Some(1),
                            level::Rule::Exact,
                            None,
                            level::Position::Last,
                        ),
                    ],
                ),
                tie::Order::new(vec![
                    tie::Entry::new(tie::Coordinate::new(0), core_column::Id::new(1), 2),
                    tie::Entry::new(tie::Coordinate::new(0), core_column::Id::new(0), -1),
                ]),
                priority::Order::new(
                    vec![
                        Some(priority::Class::new(2)),
                        None,
                        Some(priority::Class::new(0)),
                        None,
                    ],
                    Some(priority::Class::new(2)),
                ),
                annotation::Annotations::new(vec![
                    annotation::Entry::new(
                        annotation::Key::ENTITY_OWNER,
                        annotation::Target::Columns,
                        vec![Some(4), None, Some(0)],
                    ),
                    annotation::Entry::new(
                        annotation::Key::COVER_SET,
                        annotation::Target::Rows,
                        vec![None, Some(1)],
                    ),
                ]),
            )
        }

        #[test]
        fn a_problem_rebuilds_equal_from_its_written_form() {
            let original = problem();
            let written = form::Problem::of(&original).unwrap();
            let json = serde_json::to_string(&written).unwrap();
            let read: form::Problem = serde_json::from_str(&json).unwrap();

            assert_eq!(read, written);
            assert_eq!(read.rebuild().unwrap(), original);
            assert!(json.contains("\"27670116110564327421\""), "{json}");
            assert!(json.contains("\"key\":\"entity.owner\""), "{json}");
        }

        // The digest is the SHA-256 of the compact form, so it is fixed by the problem alone; the empty
        // problem's form is pinned byte for byte, so a change to the written form shows here.
        #[test]
        fn a_problem_digest_depends_on_the_problem_alone() {
            let first = form::Problem::of(&problem()).unwrap().digest().unwrap();
            let again = form::Problem::of(&problem().clone())
                .unwrap()
                .digest()
                .unwrap();
            let empty = form::Problem::of(&problem::MipProblem::default())
                .unwrap()
                .digest()
                .unwrap();

            assert_eq!(first, again);
            assert_ne!(first, empty);
            assert_eq!(
                String::from_utf8(
                    form::Problem::of(&problem::MipProblem::default())
                        .unwrap()
                        .canonical()
                        .unwrap()
                )
                .unwrap(),
                r#"{"columns":[],"rows":[],"indicators":[],"objectives":[],"levels":[],"tie":[],"priorities":{"classes":[],"indicators":null},"annotations":[]}"#
            );
        }

        // A problem written from itself gives its owned form's bytes, and so its digest, for a problem
        // with every part filled and for the empty one.
        #[test]
        fn a_problem_written_from_itself_matches_its_owned_form() {
            for listed in [problem(), problem::MipProblem::default()] {
                let owned = form::Problem::of(&listed).unwrap();

                assert_eq!(
                    serde_json::to_vec(&written::Written::of(&listed)).unwrap(),
                    owned.canonical().unwrap()
                );
                assert_eq!(
                    bundle::Checksum::written(&written::Written::of(&listed)).unwrap(),
                    owned.digest().unwrap()
                );
            }
        }

        // A free side has no value to write, so a problem with one has no written form, owned or
        // written from itself, and no digest: a value in its place would read back as a bound.
        #[test]
        fn a_problem_with_a_free_side_is_not_written() {
            let free = milp_core::model::column::Column::sided(
                milp_core::model::column::Side::Finite(0),
                milp_core::model::column::Side::Free,
                core_column::Integrality::Continuous,
            )
            .unwrap();
            let listed = problem::MipProblem::new(
                core_column::Columns::new(vec![free]),
                row::Rows::default(),
                indicator::Indicators::default(),
                objective::Objectives::default(),
                tie::Order::default(),
                priority::Order::default(),
                annotation::Annotations::default(),
            );

            assert_eq!(form::Column::of(&free), None);
            assert_eq!(form::Problem::of(&listed), None);
            assert!(bundle::Checksum::written(&written::Written::of(&listed)).is_err());
            assert!(crate::bundle::Received::whole(&listed).is_err());
            assert!(crate::bundle::Received::digest(&listed).is_err());
        }

        #[test]
        fn an_undeclared_annotation_key_or_an_inverted_box_is_refused() {
            let mut written = form::Problem::of(&problem()).unwrap();
            written.annotations.first_mut().unwrap().key = "entity.owners".to_string();
            let unknown = written.rebuild();
            let mut written = form::Problem::of(&problem()).unwrap();
            written.columns.get_mut(1).unwrap().lower = 8;
            let inverted = written.rebuild();

            assert!(
                matches!(unknown, Err(form::Error::Key { ref name }) if name == "entity.owners"),
                "{unknown:?}"
            );
            assert!(
                matches!(inverted, Err(form::Error::Bounds(_))),
                "{inverted:?}"
            );
        }

        // A part naming what the problem does not hold is refused before anything is built, so a bundle
        // edited by hand cannot hand on a problem whose rows refer to boxes that do not exist.
        #[test]
        fn a_dangling_column_row_objective_or_level_is_refused() {
            let refused = |edit: &dyn Fn(&mut form::Problem)| {
                let mut written = form::Problem::of(&problem()).unwrap();
                edit(&mut written);
                written.rebuild()
            };
            let cases = [
                (
                    refused(&|written| written.rows.get_mut(0).unwrap().terms = vec![(7, 1)]),
                    "row",
                    0,
                ),
                (
                    refused(&|written| {
                        written.rows.get_mut(1).unwrap().origin = form::Origin::Level(2)
                    }),
                    "row",
                    1,
                ),
                (
                    refused(&|written| written.objectives.get_mut(1).unwrap().terms = vec![(3, 1)]),
                    "objective",
                    1,
                ),
                (
                    refused(&|written| {
                        *written.indicators.get_mut(0).unwrap() = form::Indicator {
                            literal: 0,
                            forced: 3,
                            row: 1,
                        }
                    }),
                    "indicator",
                    0,
                ),
                (
                    refused(&|written| written.indicators.get_mut(0).unwrap().row = 99),
                    "indicator",
                    0,
                ),
                (
                    refused(&|written| written.levels.get_mut(0).unwrap().row = Some(99)),
                    "level",
                    0,
                ),
                (
                    refused(&|written| written.levels.get_mut(1).unwrap().objective = 5),
                    "level",
                    1,
                ),
                (
                    refused(&|written| written.tie.get_mut(1).unwrap().column = 3),
                    "tie entry",
                    1,
                ),
            ];

            for (result, part, at) in cases {
                assert_eq!(
                    result,
                    Err(form::Error::Dangling { part, at }),
                    "{part} {at}"
                );
            }
        }

        // A rank's amounts are integers, so a received tie entry on a continuous column is refused.
        #[test]
        fn a_tie_entry_on_a_continuous_column_is_refused() {
            let mut written = form::Problem::of(&problem()).unwrap();
            written.tie.get_mut(1).unwrap().column = 2;

            assert_eq!(written.rebuild(), Err(form::Error::Continuous { at: 1 }));
        }

        // A lazy family is code, which no form holds, so a problem with one is neither written nor
        // digested; the same problem without it is, as before.
        #[test]
        fn a_problem_with_a_lazy_family_is_not_written() {
            let plain = problem();
            let family: std::sync::Arc<dyn milp_core::space::lazy::LazyFamily + Send + Sync> =
                std::sync::Arc::new(
                    milp_core::testing::veto::Veto::new(
                        milp_core::space::lazy::Id::new(0),
                        vec![core_column::Id::new(0)],
                        1,
                        milp_core::testing::veto::Reach::Exact,
                    )
                    .unwrap(),
                );
            let lazy = plain
                .clone()
                .with_families(milp_core::space::lazy::Families::new(vec![family]))
                .unwrap();

            assert!(form::Problem::of(&lazy).is_none());
            assert!(crate::bundle::Received::digest(&lazy).is_err());
            assert!(crate::bundle::Received::whole(&lazy).is_err());
            assert!(form::Problem::of(&plain).is_some());
            assert!(crate::bundle::Received::digest(&plain).is_ok());
        }
    }
}

use std::fmt::Write as _;
use std::path::Path;
use std::{fmt, fs, io};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize, ser};
use sha2::Digest as _;

use milp_core::control::net as core_net;
use milp_core::model::problem as core_problem;

use crate::bundle::problem::written;
use crate::report::{self, document};

/// Checksummed deterministic replay bundle carrying revisions, received problems, budgets,
/// caller metadata, structured result document, and wall-time-free progress log.
///
/// Serialized on disk as a header line `milp-bundle <schema> sha256 <checksum>` followed by
/// pretty-printed JSON whose exact bytes are verified by the checksum.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bundle<C, S> {
    /// Bundle schema version (must match [`Bundle::SCHEMA`]).
    pub schema: u32,
    /// Build revisions recorded for the solver crates.
    pub revisions: Vec<report::Revision>,
    /// Problems received by the outer layer in order of arrival.
    pub received: Vec<Received>,
    /// Solve budget in deterministic work units.
    pub budget: report::Spent,
    /// Progress log work interval.
    pub interval: report::Spent,
    /// Wall-time column visibility setting used during the run.
    pub wall: report::Wall,
    /// Wall-clock safety net configuration and whether it fired.
    pub net: Net,
    /// Caller-owned settings, model payload, and comparison metadata.
    pub caller: C,
    /// Versioned result document produced by the run.
    pub document: document::Document<S>,
    /// Deterministic progress log text (with wall time omitted).
    pub log: String,
}

impl<C, S> Bundle<C, S> {
    /// Current bundle wire schema version.
    pub const SCHEMA: u32 = 1;
    /// Magic header prefix identifying a replay bundle file.
    pub const MAGIC: &'static str = "milp-bundle";

    /// Serializes `self` into its checksummed header-plus-JSON text representation.
    pub fn write(&self) -> Result<String, Error>
    where
        C: Serialize,
        S: Serialize,
    {
        let body = serde_json::to_string_pretty(self)? + "\n";
        let checksum = Checksum::of(body.as_bytes());

        Ok(format!(
            "{} {} sha256 {checksum}\n{body}",
            Bundle::<C, S>::MAGIC,
            self.schema
        ))
    }

    /// Parses and verifies a replay bundle from `text`.
    ///
    /// Fails if the header is malformed, the schema does not match [`Bundle::SCHEMA`], the
    /// SHA-256 checksum mismatches the JSON body, or any embedded problem mismatches its digest.
    pub fn read(text: &str) -> Result<Bundle<C, S>, Error>
    where
        C: DeserializeOwned,
        S: DeserializeOwned,
    {
        let (header, body) = text.split_once('\n').ok_or(Error::Header)?;
        let fields: Vec<&str> = header.split(' ').collect();
        let [magic, schema, "sha256", recorded] = fields.as_slice() else {
            return Err(Error::Header);
        };
        if *magic != Bundle::<C, S>::MAGIC {
            return Err(Error::Header);
        }
        let schema = schema.parse::<u32>().map_err(|_| Error::Header)?;
        if schema != Bundle::<C, S>::SCHEMA {
            return Err(Error::Schema {
                found: schema,
                expected: Bundle::<C, S>::SCHEMA,
            });
        }
        let computed = Checksum::of(body.as_bytes());
        if computed.get() != *recorded {
            return Err(Error::Checksum {
                recorded: recorded.to_string(),
                computed,
            });
        }
        let bundle: Bundle<C, S> = serde_json::from_str(body)?;
        if bundle.schema != schema {
            return Err(Error::Schema {
                found: bundle.schema,
                expected: schema,
            });
        }
        for (position, received) in bundle.received.iter().enumerate() {
            let Some(problem) = &received.problem else {
                continue;
            };
            let computed = problem.digest()?;
            if received.digest.as_ref() != Some(&computed) {
                return Err(Error::Digest {
                    position,
                    recorded: received.digest.clone(),
                    computed,
                });
            }
        }

        Ok(bundle)
    }

    /// Writes the checksummed bundle text to `path`.
    pub fn save(&self, path: &Path) -> Result<(), Error>
    where
        C: Serialize,
        S: Serialize,
    {
        Ok(fs::write(path, self.write()?)?)
    }

    /// Reads and verifies a replay bundle from `path`.
    pub fn load(path: &Path) -> Result<Bundle<C, S>, Error>
    where
        C: DeserializeOwned,
        S: DeserializeOwned,
    {
        Bundle::read(&fs::read_to_string(path)?)
    }
}

/// One problem received by the outer layer during a run, recorded by digest and optionally whole.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Received {
    /// Canonical SHA-256 digest of the problem, or `None` when unreachable before formation.
    pub digest: Option<Checksum>,
    /// Optional embedded serialized problem snapshot.
    pub problem: Option<problem::Problem>,
}

impl Received {
    /// Records `problem` by its canonical digest alone without embedding the full problem body.
    ///
    /// Fails if `problem` contains lazy families (which have no portable written form).
    pub fn digest(problem: &core_problem::MipProblem) -> Result<Received, serde_json::Error> {
        if !problem.families().is_empty() {
            return Err(ser::Error::custom(
                "a problem with a lazy family has no written form",
            ));
        }

        Ok(Received {
            digest: Some(Checksum::written(&written::Written::of(problem))?),
            problem: None,
        })
    }

    /// Records `problem` together with its canonical digest and embedded written snapshot.
    ///
    /// Fails if `problem` has lazy families or unbounded column sides.
    pub fn whole(problem: &core_problem::MipProblem) -> Result<Received, serde_json::Error> {
        if !problem.families().is_empty() {
            return Err(ser::Error::custom(
                "a problem with a lazy family has no written form",
            ));
        }
        let form = problem::Problem::of(problem)
            .ok_or_else(|| ser::Error::custom("a column has a free side"))?;

        Ok(Received {
            digest: Some(form.digest()?),
            problem: Some(form),
        })
    }

    /// Records a problem proved unreachable before formation (neither digest nor body).
    pub fn unreachable() -> Received {
        Received {
            digest: None,
            problem: None,
        }
    }
}

/// Lower-case hexadecimal SHA-256 checksum for replay bundles and canonical problems.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Checksum(String);

impl Checksum {
    /// Computes the SHA-256 checksum of raw `bytes`.
    pub fn of(bytes: &[u8]) -> Checksum {
        Checksum::hex(&sha2::Sha256::digest(bytes))
    }

    /// Computes the SHA-256 checksum of `value`'s compact JSON serialization streamed through a
    /// buffered hasher.
    pub fn written<T: Serialize>(value: &T) -> Result<Checksum, serde_json::Error> {
        let mut paged = io::BufWriter::with_capacity(1 << 16, Hashing::default());
        serde_json::to_writer(&mut paged, value)?;
        let hashing = paged
            .into_inner()
            .map_err(|failed| serde_json::Error::io(failed.into_error()))?;

        Ok(Checksum::hex(&hashing.finish()))
    }

    /// Wraps an already-encoded hexadecimal digest string.
    pub fn new(hex: String) -> Checksum {
        Checksum(hex)
    }

    /// Returns the lower-case hexadecimal digest string slice.
    pub fn get(&self) -> &str {
        &self.0
    }

    fn hex(bytes: &[u8]) -> Checksum {
        Checksum(bytes.iter().fold(String::new(), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        }))
    }
}

impl fmt::Display for Checksum {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// [`io::Write`] sink feeding written bytes directly into a SHA-256 hasher.
#[derive(Clone, Debug, Default)]
pub struct Hashing {
    hasher: sha2::Sha256,
}

impl Hashing {
    /// Finalizes the hasher and returns the 32-byte SHA-256 digest.
    pub fn finish(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

impl io::Write for Hashing {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.hasher.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Recorded wall-clock safety net deadline and whether it fired during the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Net {
    /// Configured wall-clock deadline.
    pub deadline: Deadline,
    /// Whether the safety net fired before the run completed.
    pub firing: Firing,
}

/// Serialized representation of a wall-clock safety-net deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Deadline {
    /// Safety net disabled.
    Off,
    /// Relative duration deadline in milliseconds from run start.
    After {
        /// Deadline duration in milliseconds.
        milliseconds: u64,
    },
    /// Absolute instant or check-count deadline (non-portable across processes).
    Until,
}

impl From<core_net::Deadline> for Deadline {
    fn from(deadline: core_net::Deadline) -> Deadline {
        match deadline {
            core_net::Deadline::Off => Deadline::Off,
            core_net::Deadline::Until(_) | core_net::Deadline::Checks(_) => Deadline::Until,
            core_net::Deadline::After(span) => Deadline::After {
                milliseconds: u64::try_from(span.as_millis()).unwrap_or(u64::MAX),
            },
        }
    }
}

/// Whether the wall-clock safety net fired during a recorded run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Firing {
    /// Safety net did not fire; the run is deterministically replayable.
    Quiet,
    /// Safety net fired; deterministic replay is refused.
    Fired,
}

/// Errors returned when writing, reading, or verifying a replay [`Bundle`].
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Underlying filesystem I/O error.
    #[error("the bundle file could not be read or written: {0}")]
    Io(#[from] io::Error),
    /// JSON serialization or deserialization error.
    #[error("the bundle is not valid JSON of its schema: {0}")]
    Json(#[from] serde_json::Error),
    /// Missing or malformed `milp-bundle <schema> sha256 <checksum>` header line.
    #[error("the bundle does not start with a line `milp-bundle <schema> sha256 <checksum>`")]
    Header,
    /// Bundle schema version does not match [`Bundle::SCHEMA`].
    #[error("the bundle has schema {found}, but this build reads schema {expected}")]
    Schema {
        /// Schema version found in the bundle.
        found: u32,
        /// Schema version supported by this build.
        expected: u32,
    },
    /// Bundle body SHA-256 checksum mismatch.
    #[error(
        "the bundle is corrupted: its first line records checksum {recorded}, but its contents hash to {computed}"
    )]
    Checksum {
        /// Checksum recorded in the header line.
        recorded: String,
        /// Checksum recomputed over the JSON body.
        computed: Checksum,
    },
    /// Embedded problem snapshot digest mismatch.
    #[error(
        "problem {position} of the bundle does not match its digest: recorded {recorded:?}, computed {computed}"
    )]
    Digest {
        /// Zero-based index in [`Bundle::received`].
        position: usize,
        /// Digest recorded alongside the problem.
        recorded: Option<Checksum>,
        /// Digest recomputed from the embedded problem.
        computed: Checksum,
    },
}

#[cfg(test)]
mod tests {
    use milp_core::model::problem;

    use crate::bundle;
    use crate::report::{self, document};

    fn bundle() -> bundle::Bundle<Vec<u32>, Vec<i64>> {
        bundle::Bundle {
            schema: bundle::Bundle::<(), ()>::SCHEMA,
            revisions: vec![report::Revision {
                name: "solver".to_string(),
                revision: "0123abcd".to_string(),
            }],
            received: vec![
                bundle::Received::whole(&problem::MipProblem::default()).unwrap(),
                bundle::Received::unreachable(),
            ],
            budget: report::Spent::of(milp_core::control::work::Units::new(1_000)),
            interval: report::Spent::of(milp_core::control::work::Units::new(100)),
            wall: report::Wall::Hidden,
            net: bundle::Net {
                deadline: bundle::Deadline::After { milliseconds: 200 },
                firing: bundle::Firing::Quiet,
            },
            caller: vec![1, 2, 3],
            document: document::Document::new(
                Vec::new(),
                "ff".to_string(),
                report::Summary {
                    status: "optimal".to_string(),
                    levels: Vec::new(),
                    work: report::Spent::default(),
                    nodes: 0,
                    cuts: Vec::new(),
                    heuristics: Vec::new(),
                    methods: Vec::new(),
                },
                Some(vec![-1]),
            ),
            log: "work\n".to_string(),
        }
    }

    #[test]
    fn a_bundle_reads_back_as_it_was_written() {
        let written = bundle();
        let text = written.write().unwrap();
        let read = bundle::Bundle::<Vec<u32>, Vec<i64>>::read(&text).unwrap();

        assert_eq!(read, written);
        assert!(text.starts_with("milp-bundle 1 sha256 "), "{text}");
    }

    #[test]
    fn a_changed_or_truncated_bundle_is_refused() {
        let text = bundle().write().unwrap();
        let changed = text.replacen("\"budget\": 1000", "\"budget\": 1001", 1);
        let truncated = text.get(..text.len() - 2).unwrap();
        let headless = text.split_once('\n').unwrap().1;
        let later = text.replacen("milp-bundle 1 ", "milp-bundle 2 ", 1);
        let read = |text: &str| bundle::Bundle::<Vec<u32>, Vec<i64>>::read(text);

        assert_ne!(changed, text);
        assert!(matches!(
            read(&changed),
            Err(bundle::Error::Checksum { .. })
        ));
        assert!(matches!(
            read(truncated),
            Err(bundle::Error::Checksum { .. })
        ));
        assert!(matches!(read(headless), Err(bundle::Error::Header)));
        assert!(matches!(
            read(&later),
            Err(bundle::Error::Schema {
                found: 2,
                expected: 1
            })
        ));
        let mut mismatched = bundle();
        if let Some(problem) = mismatched.received.first_mut().unwrap().problem.as_mut() {
            problem.tie.push(crate::bundle::problem::Entry {
                coordinate: 0,
                column: 0,
                scale: 1,
            });
        }
        assert!(matches!(
            read(&mismatched.write().unwrap()),
            Err(bundle::Error::Digest { position: 0, .. })
        ));
        assert!(
            read(&changed)
                .unwrap_err()
                .to_string()
                .contains("corrupted"),
        );
    }
}
