//! Splits MPS data records into fields, by column ranges or by whitespace.

use crate::error::{Error, Format, ParseReason};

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
    pub(super) const fn error(self, reason: ParseReason) -> Error {
        Error::Parse {
            format: Format::Mps,
            line: self.number,
            reason,
        }
    }

    /// Reports an unsupported feature on this line.
    pub(super) const fn unsupported(self, feature: &'static str) -> Error {
        Error::Unsupported {
            format: Format::Mps,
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
            _ => return Err(line.error(ParseReason::UnknownBoundType)),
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
        const REASON: ParseReason = ParseReason::InvalidRowRecord;
        match self {
            Splitter::Free => match Tokens::split(line)?.0 {
                [Some(kind), Some(name), None, None, None] => Ok((kind, name)),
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
        const REASON: ParseReason = ParseReason::InvalidColumnRecord;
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
        const REASON: ParseReason = ParseReason::InvalidVectorRecord;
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
        const REASON: ParseReason = ParseReason::InvalidBoundRecord;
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
                let (kind, set, column, value) = match tokens.0 {
                    [Some(kind), Some(column), None, None, None] => {
                        (BoundKind::parse(line, kind)?, None, column, None)
                    }
                    [Some(kind), Some(set), Some(column), None, None] => {
                        let parsed = BoundKind::parse(line, kind)?;
                        if !parsed.needs_value() && is_column(column) {
                            (parsed, Some(set), column, None)
                        } else {
                            (parsed, None, set, Some(column))
                        }
                    }
                    [Some(kind), Some(set), Some(column), Some(value), None] => (
                        BoundKind::parse(line, kind)?,
                        Some(set),
                        column,
                        Some(value),
                    ),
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
            return Err(line.error(ParseReason::MissingBoundValue));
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

/// Whitespace-separated fields of one record (at most five).
struct Tokens<'a>([Option<&'a str>; 5]);

impl<'a> Tokens<'a> {
    fn split(line: Line<'a>) -> Result<Tokens<'a>, Error> {
        let mut items = [None; 5];
        let mut slots = items.iter_mut();
        for token in line.text.split_whitespace() {
            let slot = slots
                .next()
                .ok_or_else(|| line.error(ParseReason::TooManyFields))?;
            *slot = Some(token);
        }
        Ok(Tokens(items))
    }

    /// Reads an optional leading name and one or two pairs.
    fn entries(&self, line: Line<'a>, reason: ParseReason) -> Result<VectorCard<'a>, Error> {
        let pair = |row, value| Some(Pair { row, value });
        let (set, pairs) = match self.0 {
            [Some(row), Some(value), None, None, None] => (None, [pair(row, value), None]),
            [Some(set), Some(row), Some(value), None, None] => {
                (Some(set), [pair(row, value), None])
            }
            [Some(row), Some(value), Some(other), Some(second), None] => {
                (None, [pair(row, value), pair(other, second)])
            }
            [Some(set), Some(row), Some(value), Some(other), Some(second)] => {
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
    const GAPS: [(usize, Option<usize>); 7] = [
        (0, Some(1)),
        (3, Some(4)),
        (12, Some(14)),
        (22, Some(24)),
        (36, Some(39)),
        (47, Some(49)),
        (61, None),
    ];

    fn split(line: Line<'a>) -> Result<Fields<'a>, Error> {
        if !line.text.is_ascii() || line.text.contains('\t') {
            return Err(line.error(ParseReason::NonAsciiOrTabInFixed));
        }
        if Self::GAPS.iter().any(|&(start, end)| match end {
            Some(stop) => !line.field(start, stop).is_empty(),
            None => !line.text.get(start..).map_or("", str::trim).is_empty(),
        }) {
            return Err(line.error(ParseReason::TextOutsideFixedFields));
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
    fn entries(self, line: Line<'a>, reason: ParseReason) -> Result<VectorCard<'a>, Error> {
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
