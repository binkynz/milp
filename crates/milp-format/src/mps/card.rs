//! Splits MPS data records into fields, by column ranges or by whitespace.

use crate::error::Error;

/// One input line and its one-based number.
#[derive(Clone, Copy, Debug)]
pub(super) struct Line<'a> {
    /// One-based position in the input.
    pub(super) number: usize,
    /// Content without the line terminator.
    pub(super) text: &'a str,
}

impl<'a> Line<'a> {
    /// Reports a violated rule on this line.
    pub(super) const fn error(self, reason: &'static str) -> Error {
        Error::Parse {
            format: "mps",
            line: self.number,
            reason,
        }
    }

    /// Reports an unsupported feature on this line.
    pub(super) const fn unsupported(self, feature: &'static str) -> Error {
        Error::Unsupported {
            format: "mps",
            feature,
            line: Some(self.number),
        }
    }

    /// Trimmed text of the zero-based byte columns `start..end`, empty past the end of the line.
    fn field(self, start: usize, end: usize) -> &'a str {
        self.text
            .get(start..end.min(self.text.len()))
            .map_or("", str::trim)
    }
}

/// A row name and the number that goes with it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pair<'a> {
    /// Row name.
    pub(super) row: &'a str,
    /// Unparsed number.
    pub(super) value: &'a str,
}

/// Record of the `COLUMNS` section.
#[derive(Clone, Copy, Debug)]
pub(super) enum ColumnCard<'a> {
    /// Integrality marker with its quoted keyword.
    Marker(&'a str),
    /// Coefficients of one column.
    Entries {
        /// Column name.
        name: &'a str,
        /// One or two coefficients.
        pairs: [Option<Pair<'a>>; 2],
    },
}

/// Record of the `RHS` or `RANGES` section.
#[derive(Clone, Copy, Debug)]
pub(super) struct VectorCard<'a> {
    /// Name of the vector, when given.
    pub(super) set: Option<&'a str>,
    /// One or two values.
    pub(super) pairs: [Option<Pair<'a>>; 2],
}

/// Type of a `BOUNDS` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BoundKind {
    /// `LO`.
    Lower,
    /// `UP`.
    Upper,
    /// `FX`.
    Fixed,
    /// `FR`.
    Free,
    /// `MI`.
    MinusInfinity,
    /// `PL`.
    PlusInfinity,
    /// `BV`.
    Binary,
    /// `LI`.
    IntegerLower,
    /// `UI`.
    IntegerUpper,
}

impl BoundKind {
    fn parse(line: Line<'_>, token: &str) -> Result<BoundKind, Error> {
        Ok(match token {
            "LO" => BoundKind::Lower,
            "UP" => BoundKind::Upper,
            "FX" => BoundKind::Fixed,
            "FR" => BoundKind::Free,
            "MI" => BoundKind::MinusInfinity,
            "PL" => BoundKind::PlusInfinity,
            "BV" => BoundKind::Binary,
            "LI" => BoundKind::IntegerLower,
            "UI" => BoundKind::IntegerUpper,
            "SC" => return Err(line.unsupported("semi-continuous bound")),
            "SI" => return Err(line.unsupported("semi-integer bound")),
            _ => return Err(line.error("unknown bound type")),
        })
    }

    /// Whether the record must carry a number.
    const fn needs_value(self) -> bool {
        match self {
            BoundKind::Lower
            | BoundKind::Upper
            | BoundKind::Fixed
            | BoundKind::IntegerLower
            | BoundKind::IntegerUpper => true,
            BoundKind::Free
            | BoundKind::MinusInfinity
            | BoundKind::PlusInfinity
            | BoundKind::Binary => false,
        }
    }
}

/// Record of the `BOUNDS` section.
#[derive(Clone, Copy, Debug)]
pub(super) struct BoundCard<'a> {
    /// Bound type.
    pub(super) kind: BoundKind,
    /// Name of the bound set, when given.
    pub(super) set: Option<&'a str>,
    /// Column name.
    pub(super) column: &'a str,
    /// Unparsed number; always present when the type needs one.
    pub(super) value: Option<&'a str>,
}

/// How data records split into fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Splitter {
    /// By fixed byte columns.
    Fixed,
    /// By whitespace.
    Free,
}

impl Splitter {
    /// Splits a `ROWS` record into row type and name.
    pub(super) fn row(self, line: Line<'_>) -> Result<(&str, &str), Error> {
        const REASON: &str = "a row record needs a type and a name";
        match self {
            Splitter::Free => match Tokens::split(line)?.as_slice() {
                &[kind, name] => Ok((kind, name)),
                _ => Err(line.error(REASON)),
            },
            Splitter::Fixed => {
                let fields = Fields::split(line)?;
                if fields.kind.is_empty()
                    || fields.name.is_empty()
                    || !(fields.first.is_empty() && fields.second.is_empty())
                {
                    return Err(line.error(REASON));
                }
                Ok((fields.kind, fields.name))
            }
        }
    }

    /// Splits a `COLUMNS` record.
    pub(super) fn column(self, line: Line<'_>) -> Result<ColumnCard<'_>, Error> {
        const REASON: &str = "a column record needs a name and one or two row and value pairs";
        let VectorCard { set, pairs } = match self {
            Splitter::Free => Tokens::split(line)?.entries(line, REASON)?,
            Splitter::Fixed => {
                let fields = Fields::split(line)?;
                // The keyword of a marker may stand in the fifth field, with the fourth left blank.
                if fields.kind.is_empty()
                    && fields.first.row == MARKER
                    && fields.first.value.is_empty()
                    && fields.second.value.is_empty()
                {
                    return Ok(ColumnCard::Marker(fields.second.row));
                }
                fields.entries(line, REASON)?
            }
        };
        match (set, pairs) {
            (_, [Some(pair), None]) if pair.row == MARKER => Ok(ColumnCard::Marker(pair.value)),
            (Some(name), _) => Ok(ColumnCard::Entries { name, pairs }),
            (None, _) => Err(line.error(REASON)),
        }
    }

    /// Splits an `RHS` or `RANGES` record.
    pub(super) fn vector(self, line: Line<'_>) -> Result<VectorCard<'_>, Error> {
        const REASON: &str = "a record needs one or two row and value pairs";
        match self {
            Splitter::Free => Tokens::split(line)?.entries(line, REASON),
            Splitter::Fixed => Fields::split(line)?.entries(line, REASON),
        }
    }

    /// Splits a `BOUNDS` record; `is_column` tells column names from set names and numbers.
    pub(super) fn bound(
        self,
        line: Line<'_>,
        is_column: impl Fn(&str) -> bool,
    ) -> Result<BoundCard<'_>, Error> {
        const REASON: &str = "wrong number of fields in a bound record";
        let card = match self {
            Splitter::Fixed => {
                let fields = Fields::split(line)?;
                let kind = BoundKind::parse(line, fields.kind)?;
                if fields.first.row.is_empty() || !fields.second.is_empty() {
                    return Err(line.error(REASON));
                }
                BoundCard {
                    kind,
                    set: fields.set(),
                    column: fields.first.row,
                    value: (!fields.first.value.is_empty()).then_some(fields.first.value),
                }
            }
            Splitter::Free => {
                let tokens = Tokens::split(line)?;
                let (kind, rest) = match tokens.as_slice() {
                    [kind, rest @ ..] => (BoundKind::parse(line, kind)?, rest),
                    [] => return Err(line.error(REASON)),
                };
                let (set, column, value) = match *rest {
                    [column] => (None, column, None),
                    [set, column] if !kind.needs_value() && is_column(column) => {
                        (Some(set), column, None)
                    }
                    [column, value] => (None, column, Some(value)),
                    [set, column, value] => (Some(set), column, Some(value)),
                    _ => return Err(line.error(REASON)),
                };
                BoundCard {
                    kind,
                    set,
                    column,
                    value,
                }
            }
        };
        if card.kind.needs_value() && card.value.is_none() {
            return Err(line.error("the bound type needs a value"));
        }
        Ok(card)
    }
}

/// Second field of an integrality marker.
pub(super) const MARKER: &str = "'MARKER'";

impl Pair<'_> {
    const fn is_empty(&self) -> bool {
        self.row.is_empty() && self.value.is_empty()
    }

    const fn is_complete(&self) -> bool {
        !self.row.is_empty() && !self.value.is_empty()
    }
}

/// Whitespace-separated fields of one record.
struct Tokens<'a> {
    items: [&'a str; 5],
    len: usize,
}

impl<'a> Tokens<'a> {
    fn split(line: Line<'a>) -> Result<Tokens<'a>, Error> {
        let mut tokens = Tokens {
            items: [""; 5],
            len: 0,
        };
        for token in line.text.split_whitespace() {
            let slot = tokens
                .items
                .get_mut(tokens.len)
                .ok_or_else(|| line.error("too many fields in a record"))?;
            *slot = token;
            tokens.len += 1;
        }
        Ok(tokens)
    }

    fn as_slice(&self) -> &[&'a str] {
        self.items.get(..self.len).unwrap_or(&[])
    }

    /// Reads an optional leading name and one or two pairs.
    fn entries(&self, line: Line<'a>, reason: &'static str) -> Result<VectorCard<'a>, Error> {
        let pair = |row, value| Some(Pair { row, value });
        let (set, pairs) = match *self.as_slice() {
            [row, value] => (None, [pair(row, value), None]),
            [set, row, value] => (Some(set), [pair(row, value), None]),
            [row, value, other, second] => (None, [pair(row, value), pair(other, second)]),
            [set, row, value, other, second] => {
                (Some(set), [pair(row, value), pair(other, second)])
            }
            _ => return Err(line.error(reason)),
        };
        Ok(VectorCard { set, pairs })
    }
}

/// The six fields of a fixed-column record.
struct Fields<'a> {
    kind: &'a str,
    name: &'a str,
    first: Pair<'a>,
    second: Pair<'a>,
}

impl<'a> Fields<'a> {
    /// Zero-based byte columns that no field covers.
    const GAPS: [(usize, usize); 7] = [
        (0, 1),
        (3, 4),
        (12, 14),
        (22, 24),
        (36, 39),
        (47, 49),
        (61, usize::MAX),
    ];

    fn split(line: Line<'a>) -> Result<Fields<'a>, Error> {
        if !line.text.is_ascii() || line.text.contains('\t') {
            return Err(line.error("a fixed-column record must be ASCII without tabs"));
        }
        if Self::GAPS
            .iter()
            .any(|&(start, end)| !line.field(start, end).is_empty())
        {
            return Err(line.error("text outside the fields of a fixed-column record"));
        }
        Ok(Fields {
            kind: line.field(1, 3),
            name: line.field(4, 12),
            first: Pair {
                row: line.field(14, 22),
                value: line.field(24, 36),
            },
            second: Pair {
                row: line.field(39, 47),
                value: line.field(49, 61),
            },
        })
    }

    /// The second field, or `None` when it is blank.
    fn set(&self) -> Option<&'a str> {
        (!self.name.is_empty()).then_some(self.name)
    }

    /// Reads an optional leading name and one or two pairs.
    fn entries(self, line: Line<'a>, reason: &'static str) -> Result<VectorCard<'a>, Error> {
        if !self.kind.is_empty()
            || !self.first.is_complete()
            || !(self.second.is_empty() || self.second.is_complete())
        {
            return Err(line.error(reason));
        }
        Ok(VectorCard {
            set: self.set(),
            pairs: [
                Some(self.first),
                (!self.second.is_empty()).then_some(self.second),
            ],
        })
    }
}
