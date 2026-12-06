//! Lightweight test-fixture instance builder converting synthetic descriptions into canonical `Model`s.

use crate::model::builder;
use crate::{column, model, row, term};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Continuous,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Term {
    pub(crate) column: u32,
    pub(crate) value: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Range {
    Equal(i64),
    AtLeast(i64),
    AtMost(i64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Column {
    pub(crate) lower: i64,
    pub(crate) upper: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) terms: Vec<Term>,
    pub(crate) range: Range,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Objective {
    pub(crate) terms: Vec<Term>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Instance {
    pub(crate) name: String,
    pub(crate) columns: Vec<Column>,
    pub(crate) rows: Vec<Row>,
    pub(crate) objectives: Vec<Objective>,
}

impl Instance {
    pub(crate) fn new(name: impl Into<String>) -> Instance {
        Instance {
            name: name.into(),
            columns: Vec::new(),
            rows: Vec::new(),
            objectives: Vec::new(),
        }
    }

    pub(crate) fn column(
        &mut self,
        _name: impl Into<String>,
        lower: i64,
        upper: i64,
        _kind: Kind,
    ) -> u32 {
        let id = u32::try_from(self.columns.len()).unwrap_or(u32::MAX);
        self.columns.push(Column { lower, upper });
        id
    }

    pub(crate) fn row(
        &mut self,
        _name: impl Into<String>,
        terms: impl IntoIterator<Item = Term>,
        range: Range,
    ) {
        self.rows.push(Row {
            terms: terms.into_iter().collect(),
            range,
        });
    }

    pub(crate) fn objective(
        &mut self,
        _name: impl Into<String>,
        terms: impl IntoIterator<Item = Term>,
    ) {
        self.objectives.push(Objective {
            terms: terms.into_iter().collect(),
        });
    }
}

pub(crate) fn bounds(lower: i64, upper: i64) -> column::Bounds {
    column::Bounds::new(lower, upper).unwrap()
}

pub(crate) fn terms(terms: impl IntoIterator<Item = (column::Id, i64)>) -> term::Terms {
    term::Terms::from_values(terms).unwrap()
}

pub(crate) fn between(lower: i64, upper: i64) -> row::Range {
    row::Range::between(lower, upper).unwrap()
}

// The model a milp-format instance describes, built as the integration tests build it.
pub(crate) fn model(instance: &Instance) -> model::Model {
    let mut builder = builder::Builder::new();
    let columns: Vec<column::Id> = instance
        .columns
        .iter()
        .map(|column| builder.column(bounds(column.lower, column.upper)).unwrap())
        .collect();
    let line = |line: &[Term]| {
        terms(
            line.iter()
                .map(|term| (*columns.get(term.column as usize).unwrap(), term.value)),
        )
    };

    for row in &instance.rows {
        let range = match row.range {
            Range::Equal(value) => row::Range::Equal(value),
            Range::AtLeast(value) => row::Range::AtLeast(value),
            Range::AtMost(value) => row::Range::AtMost(value),
        };
        builder.row(line(&row.terms), range).unwrap();
    }
    let mut objectives = instance.objectives.iter();
    let first = objectives.next().unwrap();
    let (mut builder, _) = builder.objective(line(&first.terms)).unwrap();
    for objective in objectives {
        builder.objective(line(&objective.terms)).unwrap();
    }

    builder.build()
}
