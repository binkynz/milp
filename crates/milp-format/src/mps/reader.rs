//! Section state machine that assembles a [`RawProblem`] from MPS text.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::coord::OrigCol;
use milp_core::domain::{Endpoint, Interval, ObjSense, RelSense, VarKind};
use milp_core::index::IndexVec;
use milp_core::raw::{RawColumn, RawConstraint, RawObjective, RawProblem, RawRow};
use milp_exact::Rational;
use milp_exact::decimal::{self, Decimal};

use super::card::{BoundCard, BoundKind, ColumnCard, Line, Splitter, VectorCard};
use crate::error::Error;

/// Part of the file that data records belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Name,
    ObjSense,
    ObjName,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    End,
}

/// Row as declared, objective included.
struct RowDraft<'a> {
    name: &'a str,
    /// `None` for an `N` row.
    sense: Option<RelSense>,
    terms: Vec<(OrigCol, Rational)>,
    rhs: Option<Rational>,
    range: Option<Rational>,
}

impl RowDraft<'_> {
    /// Combines type, right-hand side, and range.
    fn constraint(&self) -> RawConstraint {
        let Some(sense) = self.sense else {
            return RawConstraint::Free;
        };
        let rhs = self.rhs.clone().unwrap_or_default();
        let Some(range) = &self.range else {
            return match sense {
                RelSense::Le => RawConstraint::Le(rhs),
                RelSense::Eq => RawConstraint::Eq(rhs),
                RelSense::Ge => RawConstraint::Ge(rhs),
            };
        };
        let (lower, upper) = match sense {
            RelSense::Le => (&rhs - &range.abs(), rhs),
            RelSense::Ge => (rhs.clone(), &rhs + &range.abs()),
            RelSense::Eq if range.is_zero() => return RawConstraint::Eq(rhs),
            RelSense::Eq if range.is_negative() => (&rhs + range, rhs),
            RelSense::Eq => (rhs.clone(), &rhs + range),
        };
        RawConstraint::Range { lower, upper }
    }
}

/// Column as declared, with the bound sides that records have set so far.
struct ColumnDraft<'a> {
    name: &'a str,
    kind: VarKind,
    lower: Option<Endpoint<Rational>>,
    upper: Option<Endpoint<Rational>>,
    /// Line of the last bound record.
    bound_line: usize,
}

impl ColumnDraft<'_> {
    /// Applies a bound record, or returns `false` when it sets a side twice.
    fn apply(&mut self, kind: BoundKind, value: Rational) -> bool {
        let unbounded = || Some(Endpoint::Unbounded);
        let (lower, upper) = match kind {
            BoundKind::Lower | BoundKind::IntegerLower => (Some(Endpoint::Finite(value)), None),
            BoundKind::Upper | BoundKind::IntegerUpper => (None, Some(Endpoint::Finite(value))),
            BoundKind::Fixed => (
                Some(Endpoint::Finite(value.clone())),
                Some(Endpoint::Finite(value)),
            ),
            BoundKind::Free => (unbounded(), unbounded()),
            BoundKind::MinusInfinity => (unbounded(), None),
            BoundKind::PlusInfinity => (None, unbounded()),
            BoundKind::Binary => {
                let fresh =
                    self.kind != VarKind::Binary && self.lower.is_none() && self.upper.is_none();
                self.kind = VarKind::Binary;
                return fresh;
            }
        };
        if (lower.is_some() && self.lower.is_some()) || (upper.is_some() && self.upper.is_some()) {
            return false;
        }
        if matches!(kind, BoundKind::IntegerLower | BoundKind::IntegerUpper)
            && self.kind == VarKind::Continuous
        {
            self.kind = VarKind::Integer;
        }
        self.lower = lower.or_else(|| self.lower.take());
        self.upper = upper.or_else(|| self.upper.take());
        true
    }

    /// Fills in default sides.
    fn finish(self) -> Result<RawColumn, Error> {
        let binary = self.kind == VarKind::Binary;
        let below_zero =
            matches!(&self.upper, Some(Endpoint::Finite(upper)) if upper.is_negative());
        let lower = self.lower.unwrap_or(if below_zero && !binary {
            Endpoint::Unbounded
        } else {
            Endpoint::Finite(Rational::ZERO)
        });
        let upper = self.upper.unwrap_or(if binary {
            Endpoint::Finite(Rational::ONE)
        } else {
            Endpoint::Unbounded
        });
        let bounds = Interval::new(lower, upper).map_err(|_| Error::Parse {
            format: "mps",
            line: self.bound_line,
            reason: "the lower bound of a column exceeds its upper bound",
        })?;
        Ok(RawColumn {
            name: self.name.to_owned(),
            kind: self.kind,
            bounds,
        })
    }
}

/// Name of the first vector of a section; records of other vectors do not apply.
#[derive(Default)]
struct Selection<'a>(Option<&'a str>);

impl<'a> Selection<'a> {
    /// Whether records under `set` apply. A blank name counts as a name of its own.
    fn accepts(&mut self, set: Option<&'a str>) -> bool {
        let key = set.unwrap_or("");
        *self.0.get_or_insert(key) == key
    }
}

/// Error together with how far parsing got.
pub(super) struct Failure {
    /// Cause, which may refer to an earlier line.
    pub(super) error: Error,
    /// Number of the last line looked at, or `usize::MAX` when every record was accepted.
    pub(super) reached: usize,
}

impl Failure {
    const fn at_end(error: Error) -> Failure {
        Failure {
            error,
            reached: usize::MAX,
        }
    }
}

/// Parser state between lines.
pub(super) struct Reader<'a> {
    splitter: Splitter,
    section: Option<Section>,
    seen: BTreeSet<Section>,
    name: &'a str,
    sense: Option<ObjSense>,
    objective: Option<(&'a str, usize)>,
    row_index: BTreeMap<&'a str, usize>,
    rows: Vec<RowDraft<'a>>,
    col_index: BTreeMap<&'a str, OrigCol>,
    cols: IndexVec<OrigCol, ColumnDraft<'a>>,
    /// Column of the previous record.
    current: Option<(&'a str, OrigCol)>,
    /// Line of the integrality marker that is still open.
    integer_since: Option<usize>,
    rhs_set: Selection<'a>,
    range_set: Selection<'a>,
    bound_set: Selection<'a>,
}

impl<'a> Reader<'a> {
    /// Parses a whole document. Text after `ENDATA` is ignored.
    pub(super) fn parse(text: &'a str, splitter: Splitter) -> Result<RawProblem, Failure> {
        let mut reader = Reader {
            splitter,
            section: None,
            seen: BTreeSet::new(),
            name: "",
            sense: None,
            objective: None,
            row_index: BTreeMap::new(),
            rows: Vec::new(),
            col_index: BTreeMap::new(),
            cols: IndexVec::new(),
            current: None,
            integer_since: None,
            rhs_set: Selection::default(),
            range_set: Selection::default(),
            bound_set: Selection::default(),
        };
        for (index, text) in text.lines().enumerate() {
            let line = Line {
                number: index + 1,
                text,
            };
            if text.starts_with('*') || text.trim().is_empty() {
                continue;
            }
            let result = if text.starts_with(char::is_whitespace) {
                reader.data(line)
            } else {
                reader.header(line)
            };
            result.map_err(|error| Failure {
                error,
                reached: line.number,
            })?;
            if reader.section == Some(Section::End) {
                return reader.finish().map_err(Failure::at_end);
            }
        }
        Err(Failure::at_end(Error::UnexpectedEof {
            format: "mps",
            expected: "ENDATA",
        }))
    }

    fn header(&mut self, line: Line<'a>) -> Result<(), Error> {
        let (keyword, rest) = line
            .text
            .split_once(char::is_whitespace)
            .unwrap_or((line.text, ""));
        let rest = rest.trim();
        let section = match keyword {
            "NAME" => Section::Name,
            "OBJSENSE" => Section::ObjSense,
            "OBJNAME" => Section::ObjName,
            "ROWS" => Section::Rows,
            "COLUMNS" => Section::Columns,
            "RHS" => Section::Rhs,
            "RANGES" => Section::Ranges,
            "BOUNDS" => Section::Bounds,
            "ENDATA" => Section::End,
            "SOS" | "SOS1" | "SOS2" => return Err(line.unsupported("special ordered sets")),
            "INDICATORS" => return Err(line.unsupported("indicator constraints")),
            "QUADOBJ" | "QMATRIX" | "QSECTION" | "QCMATRIX" => {
                return Err(line.unsupported("quadratic terms"));
            }
            "CSECTION" => return Err(line.unsupported("conic constraints")),
            "LAZYCONS" | "USERCUTS" => return Err(line.unsupported("lazy constraints and cuts")),
            // The direction may also stand unindented on its own line.
            _ if self.section == Some(Section::ObjSense) => return self.data(line),
            _ => return Err(line.error("unknown section")),
        };
        if !self.seen.insert(section) {
            return Err(line.error("repeated section"));
        }
        let required = match section {
            Section::Name | Section::ObjSense | Section::ObjName | Section::Rows => None,
            Section::Columns => Some(Section::Rows),
            Section::Rhs | Section::Ranges | Section::Bounds | Section::End => {
                Some(Section::Columns)
            }
        };
        if required.is_some_and(|required| !self.seen.contains(&required)) {
            return Err(line.error("section before the ROWS or COLUMNS it depends on"));
        }
        self.section = Some(section);
        match section {
            Section::Name => self.name = rest,
            _ if rest.is_empty() => {}
            Section::ObjSense => self.objective_sense(line, rest)?,
            Section::ObjName => self.objective_name(line, rest)?,
            _ => return Err(line.error("unexpected text after a section keyword")),
        }
        Ok(())
    }

    fn data(&mut self, line: Line<'a>) -> Result<(), Error> {
        match self.section {
            Some(Section::ObjSense) => self.objective_sense(line, line.text.trim()),
            Some(Section::ObjName) => self.objective_name(line, line.text.trim()),
            Some(Section::Rows) => self.row(line),
            Some(Section::Columns) => self.column(line),
            Some(Section::Rhs) => {
                let card = self.splitter.vector(line)?;
                let applies = self.rhs_set.accepts(card.set);
                self.vector(line, card, applies, |row| ("rhs", &mut row.rhs))
            }
            Some(Section::Ranges) => {
                let card = self.splitter.vector(line)?;
                let applies = self.range_set.accepts(card.set);
                self.vector(line, card, applies, |row| ("range", &mut row.range))
            }
            Some(Section::Bounds) => self.bound(line),
            None | Some(Section::Name | Section::End) => {
                Err(line.error("data record outside a section"))
            }
        }
    }

    fn objective_sense(&mut self, line: Line<'a>, text: &str) -> Result<(), Error> {
        let matches = |words: [&str; 2]| words.iter().any(|word| text.eq_ignore_ascii_case(word));
        let sense = if matches(["MIN", "MINIMIZE"]) {
            ObjSense::Minimize
        } else if matches(["MAX", "MAXIMIZE"]) {
            ObjSense::Maximize
        } else {
            return Err(line.error("unknown objective sense"));
        };
        match self.sense.replace(sense) {
            Some(_) => Err(line.error("repeated objective sense")),
            None => Ok(()),
        }
    }

    fn objective_name(&mut self, line: Line<'a>, name: &'a str) -> Result<(), Error> {
        match self.objective.replace((name, line.number)) {
            Some(_) => Err(line.error("repeated objective name")),
            None => Ok(()),
        }
    }

    fn row(&mut self, line: Line<'a>) -> Result<(), Error> {
        let (kind, name) = self.splitter.row(line)?;
        let sense = match kind {
            "N" => None,
            "L" => Some(RelSense::Le),
            "E" => Some(RelSense::Eq),
            "G" => Some(RelSense::Ge),
            _ => return Err(line.error("unknown row type")),
        };
        let count = self.rows.len();
        if u32::try_from(count).is_err() {
            return Err(Error::CapacityExceeded {
                kind: "rows",
                count,
                max: u32::MAX,
            });
        }
        if self.row_index.insert(name, count).is_some() {
            return Err(Self::duplicate(line, "row", name));
        }
        self.rows.push(RowDraft {
            name,
            sense,
            terms: Vec::new(),
            rhs: None,
            range: None,
        });
        Ok(())
    }

    fn column(&mut self, line: Line<'a>) -> Result<(), Error> {
        let (name, pairs) = match self.splitter.column(line)? {
            ColumnCard::Marker(keyword) => return self.marker(line, keyword),
            ColumnCard::Entries { name, pairs } => (name, pairs),
        };
        let col = match self.current {
            Some((current, col)) if current == name => col,
            _ => self.declare_column(line, name)?,
        };
        for pair in pairs.into_iter().flatten() {
            let value = Self::number(line, pair.value)?;
            let row = self.row_mut(line, pair.row)?;
            if !value.is_zero() {
                row.terms.push((col, value));
            }
        }
        Ok(())
    }

    fn declare_column(&mut self, line: Line<'a>, name: &'a str) -> Result<OrigCol, Error> {
        let count = self.cols.len();
        if u32::try_from(count).is_err() {
            return Err(Error::CapacityExceeded {
                kind: "columns",
                count,
                max: u32::MAX,
            });
        }
        if self.col_index.contains_key(name) {
            return Err(Self::duplicate(line, "column", name));
        }
        let kind = match self.integer_since {
            Some(_) => VarKind::Integer,
            None => VarKind::Continuous,
        };
        let col = self.cols.push(ColumnDraft {
            name,
            kind,
            lower: None,
            upper: None,
            bound_line: line.number,
        })?;
        self.col_index.insert(name, col);
        self.current = Some((name, col));
        Ok(col)
    }

    fn marker(&mut self, line: Line<'a>, keyword: &str) -> Result<(), Error> {
        self.current = None;
        self.integer_since = match (keyword, self.integer_since) {
            ("'INTORG'", None) => Some(line.number),
            ("'INTEND'", Some(_)) => None,
            ("'INTORG'", Some(_)) => return Err(line.error("INTORG inside an integer block")),
            ("'INTEND'", None) => return Err(line.error("INTEND outside an integer block")),
            _ => return Err(line.error("unknown marker")),
        };
        Ok(())
    }

    /// Stores the values of an `RHS` or `RANGES` record in the field that `slot` selects.
    fn vector(
        &mut self,
        line: Line<'a>,
        card: VectorCard<'a>,
        applies: bool,
        slot: impl for<'r> Fn(&'r mut RowDraft<'a>) -> (&'static str, &'r mut Option<Rational>),
    ) -> Result<(), Error> {
        for pair in card.pairs.into_iter().flatten() {
            let value = Self::number(line, pair.value)?;
            let (kind, slot) = slot(self.row_mut(line, pair.row)?);
            if applies && slot.replace(value).is_some() {
                return Err(Self::duplicate(line, kind, pair.row));
            }
        }
        Ok(())
    }

    fn bound(&mut self, line: Line<'a>) -> Result<(), Error> {
        let index = &self.col_index;
        let BoundCard {
            kind,
            set,
            column,
            value,
        } = self.splitter.bound(line, |name| index.contains_key(name))?;
        let draft = index
            .get(column)
            .and_then(|&col| self.cols.get_mut(col))
            .ok_or_else(|| Self::unknown(line, "column", column))?;
        // Types without a value tolerate one, as long as it is a number.
        let value = value.map_or(Ok(Rational::ZERO), |text| Self::number(line, text))?;
        if self.bound_set.accepts(set) {
            draft.bound_line = line.number;
            if !draft.apply(kind, value) {
                return Err(Self::duplicate(line, "bound", column));
            }
        }
        Ok(())
    }

    fn row_mut(&mut self, line: Line<'a>, name: &str) -> Result<&mut RowDraft<'a>, Error> {
        self.row_index
            .get(name)
            .and_then(|&index| self.rows.get_mut(index))
            .ok_or_else(|| Self::unknown(line, "row", name))
    }

    /// Picks the objective and builds the model.
    fn finish(self) -> Result<RawProblem, Error> {
        if let Some(line) = self.integer_since {
            return Err(Error::Parse {
                format: "mps",
                line,
                reason: "INTORG without INTEND",
            });
        }
        let mut free = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.sense.is_none());
        let objective = match self.objective {
            None => free.next(),
            Some((name, line)) => Some(free.find(|(_, row)| row.name == name).ok_or_else(
                || Error::UnknownName {
                    kind: "objective",
                    name: name.to_owned(),
                    line,
                },
            )?),
        };
        let objective = objective.map(|(index, _)| index);

        let mut problem = RawProblem::new(self.name);
        // Taking the drafts apart by value needs the owned vector behind the index.
        let mut cols = self.cols;
        let mut drafts = Vec::with_capacity(cols.len());
        while let Some((_, draft)) = cols.pop() {
            drafts.push(draft);
        }
        for draft in drafts.into_iter().rev() {
            problem.add_col(draft.finish()?)?;
        }
        for (index, row) in self.rows.into_iter().enumerate() {
            if Some(index) == objective {
                problem.add_objective(RawObjective {
                    name: row.name.to_owned(),
                    sense: self.sense.unwrap_or(ObjSense::Minimize),
                    offset: -row.rhs.unwrap_or_default(),
                    terms: row.terms,
                });
            } else {
                problem.add_row(RawRow {
                    name: row.name.to_owned(),
                    constraint: row.constraint(),
                    terms: row.terms,
                })?;
            }
        }
        problem.validate()?;
        Ok(problem)
    }

    /// Parses a decimal literal without rounding.
    fn number(line: Line<'_>, text: &str) -> Result<Rational, Error> {
        match text.parse::<Decimal>() {
            Ok(value) => Ok(value.to_rational()),
            Err(error) => Err(Error::InvalidNumber {
                format: "mps",
                line: line.number,
                reason: match error {
                    decimal::Error::ScaleOutOfRange => "the decimal exponent is out of range",
                    _ => "not a decimal number",
                },
            }),
        }
    }

    fn duplicate(line: Line<'_>, kind: &'static str, name: &str) -> Error {
        Error::DuplicateName {
            kind,
            name: name.to_owned(),
            line: line.number,
        }
    }

    fn unknown(line: Line<'_>, kind: &'static str, name: &str) -> Error {
        Error::UnknownName {
            kind,
            name: name.to_owned(),
            line: line.number,
        }
    }
}
