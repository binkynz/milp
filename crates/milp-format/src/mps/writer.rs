//! Canonical free-format MPS writer.
//!
//! Every record names its vector and carries one value, columns without coefficients keep an
//! explicit zero, and integer columns without an upper bound say so, because some dialects
//! default them to one. Reading the text back yields the same model with merged terms.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Write as _;

use milp_core::coord::OrigCol;
use milp_core::domain::{Endpoint, ObjSense, VarKind};
use milp_core::index::IndexVec;
use milp_core::raw::{RawColumn, RawConstraint, RawObjective, RawProblem};
use milp_exact::Rational;
use milp_exact::decimal::Decimal;

use super::card::MARKER;
use crate::error::{Error, Format};

/// Row ready for output, objective included.
struct Line<'a> {
    name: &'a str,
    kind: char,
    rhs: Rational,
    range: Option<Rational>,
}

impl<'a> Line<'a> {
    fn objective(objective: &'a RawObjective) -> Line<'a> {
        Line {
            name: &objective.name,
            kind: 'N',
            rhs: -&objective.offset,
            range: None,
        }
    }

    fn row(name: &'a str, constraint: &RawConstraint) -> Line<'a> {
        let (kind, rhs, range) = match constraint {
            RawConstraint::Le(rhs) => ('L', rhs.clone(), None),
            RawConstraint::Eq(rhs) => ('E', rhs.clone(), None),
            RawConstraint::Ge(rhs) => ('G', rhs.clone(), None),
            RawConstraint::Range { lower, upper } => ('G', lower.clone(), Some(upper - lower)),
            RawConstraint::Free => ('N', Rational::ZERO, None),
        };
        Line {
            name,
            kind,
            rhs,
            range,
        }
    }
}

/// Coefficients of each column, keyed by output row.
struct Matrix(IndexVec<OrigCol, BTreeMap<usize, Rational>>);

impl Matrix {
    /// Transposes objective and rows, adding up repeated terms.
    fn transpose(problem: &RawProblem) -> Result<Matrix, Error> {
        let mut cols: IndexVec<OrigCol, BTreeMap<usize, Rational>> =
            IndexVec::with_capacity(problem.cols.len());
        for _ in problem.cols.iter() {
            cols.push(BTreeMap::new())
                .map_err(|err| Error::CapacityExceeded {
                    kind: crate::error::SymbolKind::Column,
                    count: err.count,
                    max: err.max,
                })?;
        }
        let rows = problem.rows.iter().map(|(_, row)| &row.terms);
        let all = problem.objectives.iter().map(|obj| &obj.terms).chain(rows);
        for (row, terms) in all.enumerate() {
            for (col, value) in terms {
                if let Some(column) = cols.get_mut(*col) {
                    *column.entry(row).or_default() += value;
                }
            }
        }
        Ok(Matrix(cols))
    }
}

/// Canonical free-format MPS writer.
#[derive(Debug)]
pub struct Writer {
    out: Vec<u8>,
}

impl Writer {
    /// Renders a whole model, so an unsupported one produces no partial output.
    pub(super) fn render(problem: &RawProblem) -> Result<Vec<u8>, Error> {
        Self::check_model(problem)?;
        let objective = problem.objectives.first();
        let lines: Vec<Line<'_>> = objective
            .map(Line::objective)
            .into_iter()
            .chain(
                problem
                    .rows
                    .iter()
                    .map(|(_, row)| Line::row(&row.name, &row.constraint)),
            )
            .collect();

        let mut writer = Writer { out: Vec::new() };
        if problem.name.is_empty() {
            writer.line(format_args!("NAME"))?;
        } else {
            writer.line(format_args!("NAME {}", problem.name))?;
        }
        if let Some(objective) = objective {
            let sense = match objective.sense {
                ObjSense::Minimize => "MIN",
                ObjSense::Maximize => "MAX",
            };
            writer.line(format_args!("OBJSENSE\n    {sense}"))?;
        }
        writer.line(format_args!("ROWS"))?;
        for line in &lines {
            writer.line(format_args!(" {}  {}", line.kind, line.name))?;
        }
        writer.columns(problem, &lines)?;
        writer.vector("RHS", "RHS", &lines, |line| {
            (!line.rhs.is_zero()).then_some(&line.rhs)
        })?;
        writer.vector("RANGES", "RNG", &lines, |line| line.range.as_ref())?;
        writer.line(format_args!("BOUNDS"))?;
        for (_, column) in problem.cols.iter() {
            writer.bounds(column)?;
        }
        writer.line(format_args!("ENDATA"))?;
        Ok(writer.out)
    }

    fn line(&mut self, text: fmt::Arguments<'_>) -> Result<(), Error> {
        writeln!(self.out, "{text}").map_err(|source| Error::Io {
            context: "MPS formatting",
            source,
        })
    }

    fn columns(&mut self, problem: &RawProblem, lines: &[Line<'_>]) -> Result<(), Error> {
        let matrix = Matrix::transpose(problem)?;
        self.line(format_args!("COLUMNS"))?;
        let mut integral = false;
        for (col, column) in problem.cols.iter() {
            if column.kind.is_integral() != integral {
                integral = !integral;
                let keyword = if integral { "'INTORG'" } else { "'INTEND'" };
                self.line(format_args!("    MARKER  {MARKER}  {keyword}"))?;
            }
            let mut empty = true;
            for (&row, value) in matrix.0.get(col).into_iter().flatten() {
                if let (Some(line), false) = (lines.get(row), value.is_zero()) {
                    let value = Self::decimal(value)?;
                    self.line(format_args!("    {}  {}  {value}", column.name, line.name))?;
                    empty = false;
                }
            }
            if empty {
                let line = lines
                    .first()
                    .ok_or_else(|| Self::unsupported("columns without a row or objective"))?;
                self.line(format_args!("    {}  {}  0", column.name, line.name))?;
            }
        }
        if integral {
            self.line(format_args!("    MARKER  {MARKER}  'INTEND'"))?;
        }
        Ok(())
    }

    fn vector<'l>(
        &mut self,
        section: &str,
        set: &str,
        lines: &'l [Line<'_>],
        value: impl Fn(&'l Line<'_>) -> Option<&'l Rational>,
    ) -> Result<(), Error> {
        self.line(format_args!("{section}"))?;
        for line in lines {
            if let Some(value) = value(line) {
                let value = Self::decimal(value)?;
                self.line(format_args!("    {set}  {}  {value}", line.name))?;
            }
        }
        Ok(())
    }

    fn bounds(&mut self, column: &RawColumn) -> Result<(), Error> {
        let name = &column.name;
        let binary = column.kind == VarKind::Binary;
        if binary {
            self.line(format_args!(" BV BND  {name}"))?;
        }
        match (column.bounds.lower(), column.bounds.upper()) {
            (Endpoint::Finite(lower), Endpoint::Finite(upper)) if lower == upper => {
                let value = Self::decimal(lower)?;
                return self.line(format_args!(" FX BND  {name}  {value}"));
            }
            (Endpoint::Unbounded, Endpoint::Unbounded) => {
                return self.line(format_args!(" FR BND  {name}"));
            }
            _ => {}
        }
        match column.bounds.lower() {
            Endpoint::Unbounded => self.line(format_args!(" MI BND  {name}"))?,
            Endpoint::Finite(lower) if lower.is_zero() => {}
            Endpoint::Finite(lower) => {
                let value = Self::decimal(lower)?;
                self.line(format_args!(" LO BND  {name}  {value}"))?;
            }
        }
        match column.bounds.upper() {
            Endpoint::Finite(upper) if binary && *upper == Rational::ONE => {}
            Endpoint::Finite(upper) => {
                let value = Self::decimal(upper)?;
                self.line(format_args!(" UP BND  {name}  {value}"))?;
            }
            Endpoint::Unbounded if column.kind == VarKind::Integer => {
                self.line(format_args!(" PL BND  {name}"))?;
            }
            Endpoint::Unbounded => {}
        }
        Ok(())
    }
    /// Rejects models that the format cannot represent.
    fn check_model(problem: &RawProblem) -> Result<(), Error> {
        if problem.objectives.len() > 1 {
            return Err(Self::unsupported("multiple objectives"));
        }
        if !problem.levels.is_empty() {
            return Err(Self::unsupported("priority levels"));
        }
        problem.validate()?;
        let free = |constraint: &RawConstraint| matches!(constraint, RawConstraint::Free);
        if problem.objectives.is_empty()
            && problem.rows.iter().any(|(_, row)| free(&row.constraint))
        {
            // The first free row would read back as the objective.
            return Err(Self::unsupported("free rows without an objective"));
        }
        if problem.name.trim() != problem.name || problem.name.contains(char::is_control) {
            return Err(Self::unsupported(
                "model name with outer whitespace or controls",
            ));
        }
        let rows = problem.rows.iter().map(|(_, row)| row.name.as_str());
        let objectives = problem.objectives.iter().map(|obj| obj.name.as_str());
        Self::check_names(objectives.chain(rows))?;
        Self::check_names(problem.cols.iter().map(|(_, col)| col.name.as_str()))
    }

    /// Rejects names of one namespace that would not read back as one distinct field.
    fn check_names<'a>(names: impl Iterator<Item = &'a str>) -> Result<(), Error> {
        let mut seen = BTreeSet::new();
        for name in names {
            if name.is_empty() || name.contains(|c: char| c.is_whitespace() || c.is_control()) {
                return Err(Self::unsupported("empty names or names with whitespace"));
            }
            if name == MARKER {
                return Err(Self::unsupported("names equal to the marker keyword"));
            }
            if !seen.insert(name) {
                return Err(Self::unsupported("duplicate names"));
            }
        }
        Ok(())
    }

    /// Converts to a terminating decimal, which exists when the denominator is `2^a * 5^b`.
    fn decimal(value: &Rational) -> Result<Decimal, Error> {
        Decimal::try_from_rational(value).map_err(|err| match err {
            milp_exact::decimal::Error::NonTerminating
            | milp_exact::decimal::Error::InvalidLiteral => {
                Self::unsupported("number without a finite decimal form")
            }
            milp_exact::decimal::Error::ScaleOutOfRange => {
                Self::unsupported("number with a decimal exponent out of range")
            }
            _ => Self::unsupported("decimal conversion failed"),
        })
    }

    const fn unsupported(feature: &'static str) -> Error {
        Error::Unsupported {
            format: Format::Mps,
            feature,
            line: None,
        }
    }
}
