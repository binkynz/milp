//! Exact decimal-preserving MPS parser, writer, and [`core_raw::RawModel`] conversion.

mod lexer;
mod lowering;
mod permute;
mod raw;
mod reader;
mod writer;

use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use milp_core::raw as core_raw;
use milp_exact::decimal;

/// Parsed MPS linear / mixed-integer program retaining exact decimal literals and section order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mps {
    name: String,
    sense: Sense,
    objname: Option<String>,
    sections: Sections,
    // A bound, right-hand side or range at or past this in magnitude is treated as infinite.
    infinity: decimal::Decimal,
}

impl Mps {
    const INFINITY: i128 = 10_i128.pow(20);

    /// Creates an `Mps` model from its problem `name`, optimization `sense`, and data `sections`,
    /// using the default infinity threshold of `10^20`.
    pub fn new(name: String, sense: Sense, sections: Sections) -> Mps {
        Mps {
            name,
            sense,
            objname: None,
            sections,
            infinity: decimal::Decimal::integer(Mps::INFINITY),
        }
    }

    /// Problem name from the `NAME` header.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Optimization direction (`Minimise` by default unless `OBJSENSE` specifies `MAX`).
    pub fn sense(&self) -> Sense {
        self.sense
    }

    /// Selected objective row name from an `OBJNAME` section, if present.
    pub fn objname(&self) -> Option<&str> {
        self.objname.as_deref()
    }

    /// Returns a copy with `objname` replaced.
    pub fn with_objname(self, objname: Option<String>) -> Mps {
        Mps { objname, ..self }
    }

    /// Rows in file order.
    pub fn rows(&self) -> &[Row] {
        self.sections.rows()
    }

    /// Columns in file order.
    pub fn columns(&self) -> &[Column] {
        self.sections.columns()
    }

    /// Right-hand-side entries in file order.
    pub fn rhs(&self) -> &[Entry] {
        self.sections.rhs()
    }

    /// Range entries in file order.
    pub fn ranges(&self) -> &[Entry] {
        self.sections.ranges()
    }

    /// Bound records in file order.
    pub fn bounds(&self) -> &[Bound] {
        self.sections.bounds()
    }

    /// Returns a copy with `name` replaced.
    pub fn with_name(self, name: String) -> Mps {
        Mps { name, ..self }
    }

    /// Magnitude threshold at or above which bounds, RHS, or ranges are interpreted as infinite.
    pub fn infinity(&self) -> &decimal::Decimal {
        &self.infinity
    }

    /// Returns a copy with a custom `infinity` threshold.
    pub fn with_infinity(self, infinity: decimal::Decimal) -> Mps {
        Mps { infinity, ..self }
    }

    /// Returns a copy with its `BOUNDS` section replaced by `bounds`.
    pub fn with_bounds(self, bounds: Vec<Bound>) -> Mps {
        Mps {
            sections: self.sections.with_bounds(bounds),
            ..self
        }
    }

    /// Returns a copy with all `RHS` entries targeting `row` removed.
    pub fn without_rhs_row(mut self, row: usize) -> Mps {
        self.sections.drop_rhs_row(row);
        self
    }

    /// Parses free- or fixed-format MPS text.
    pub fn parse(text: &str) -> Result<Mps, Error> {
        reader::parse(text)
    }

    /// Reads and parses an MPS file (or `.gz` gzip-compressed MPS file) from `path`.
    pub fn read(path: &Path) -> Result<Mps, Error> {
        let bytes = fs::read(path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let gzipped = path.extension().is_some_and(|extension| extension == "gz");
        let text = if gzipped {
            let mut text = String::new();
            GzDecoder::new(bytes.as_slice())
                .read_to_string(&mut text)
                .map_err(|source| Error::Io {
                    path: path.display().to_string(),
                    source,
                })?;
            text
        } else {
            String::from_utf8(bytes).map_err(|_| Error::Encoding)?
        };

        Mps::parse(&text)
    }

    /// Serializes this model to canonical MPS text.
    pub fn text(&self) -> Result<String, Error> {
        writer::text(self)
    }

    /// Writes this model to `path`, gzip-compressing automatically when the extension is `.gz`.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let io = |source| Error::Io {
            path: path.display().to_string(),
            source,
        };
        let text = self.text()?;
        let gzipped = path.extension().is_some_and(|extension| extension == "gz");

        if !gzipped {
            return fs::write(path, text).map_err(io);
        }

        let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(text.as_bytes()).map_err(io)?;
        fs::write(path, encoder.finish().map_err(io)?).map_err(io)
    }

    /// Index of the primary objective row (matching `OBJNAME` if set, otherwise the first `N` /
    /// free row), if present.
    pub fn objective(&self) -> Option<usize> {
        if let Some(ref target) = self.objname {
            return self
                .rows()
                .iter()
                .position(|row| row.kind == Kind::Free && row.name == *target);
        }

        self.rows().iter().position(|row| row.kind == Kind::Free)
    }

    /// Resolves each column's `(lower, upper)` decimal bounds in file order (`None` means free).
    pub fn boxes(
        &self,
    ) -> Result<Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)>, Error> {
        lowering::Boxing::new(self).boxes()
    }

    /// Resolves each column's integrality kind from `INTORG`/`INTEND` markers and `LI`/`UI`/`BV`
    /// bounds.
    pub fn kinds(&self) -> Vec<core_raw::RawVarKind> {
        lowering::Boxing::new(self).kinds()
    }

    /// Returns `true` if any column is marked integer or binary.
    pub fn has_integers(&self) -> bool {
        self.kinds().contains(&core_raw::RawVarKind::Integer)
    }

    /// Returns the sorted zero-based indices of all integer or binary columns.
    pub fn integer_indices(&self) -> Vec<usize> {
        self.kinds()
            .into_iter()
            .enumerate()
            .filter_map(|(idx, kind)| (kind == core_raw::RawVarKind::Integer).then_some(idx))
            .collect()
    }

    /// Returns a continuous relaxation copy of this MPS problem with all integer markers and
    /// `LI`/`UI`/`BV` bounds converted to continuous `LO`/`UP` bounds.
    pub fn relax_integrality(&self) -> Mps {
        let columns: Vec<Column> = self
            .columns()
            .iter()
            .map(|col| Column {
                name: col.name.clone(),
                kind: core_raw::RawVarKind::Continuous,
                entries: col.entries.clone(),
            })
            .collect();

        let mut bounds = Vec::with_capacity(self.bounds().len());
        for b in self.bounds() {
            match b.kind {
                Limit::IntegerLower => bounds.push(Bound {
                    column: b.column,
                    kind: Limit::Lower,
                    value: b.value.clone(),
                }),
                Limit::IntegerUpper => bounds.push(Bound {
                    column: b.column,
                    kind: Limit::Upper,
                    value: b.value.clone(),
                }),
                Limit::Binary => {
                    bounds.push(Bound {
                        column: b.column,
                        kind: Limit::Lower,
                        value: Some(decimal::Decimal::integer(0)),
                    });
                    bounds.push(Bound {
                        column: b.column,
                        kind: Limit::Upper,
                        value: Some(decimal::Decimal::integer(1)),
                    });
                }
                other => bounds.push(Bound {
                    column: b.column,
                    kind: other,
                    value: b.value.clone(),
                }),
            }
        }

        let sections = Sections::new(
            self.rows().to_vec(),
            columns,
            self.rhs().to_vec(),
            self.ranges().to_vec(),
            bounds,
        );
        Mps::new(self.name().to_owned(), self.sense(), sections)
            .with_objname(self.objname().map(ToOwned::to_owned))
            .with_infinity(self.infinity().clone())
    }

    /// Returns the objective's constant offset in the file's sense (the negated last `RHS` entry
    /// on the primary objective row, unaffected by `infinity`).
    pub fn constant(&self) -> decimal::Decimal {
        self.objective()
            .and_then(|objective| self.rhs().iter().rev().find(|entry| entry.row == objective))
            .map_or_else(
                || decimal::Decimal::integer(0),
                |entry| entry.value.negated(),
            )
    }

    /// Resolves each row's `(lower, upper)` decimal right-hand sides (`None` for an open side).
    pub fn sides(
        &self,
    ) -> Result<Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)>, Error> {
        let threshold = lowering::Threshold::new(&self.infinity);
        let rhs = Mps::by_row(self.rhs(), self.rows().len());
        let ranges = Mps::by_row(self.ranges(), self.rows().len());
        let far = |rhs: &decimal::Decimal,
                   step: &decimal::Decimal|
         -> Result<Option<decimal::Decimal>, Error> {
            if threshold.reaches(step) {
                return Ok(None);
            }

            Ok(Some(rhs.add(step)?))
        };

        self.rows()
            .iter()
            .zip(rhs)
            .zip(ranges)
            .map(|((row, rhs), range)| {
                let rhs = rhs.unwrap_or_else(|| decimal::Decimal::integer(0));
                let refused = || Error::InfiniteSide {
                    row: row.name.clone(),
                };
                if row.kind != Kind::Free && range.is_some() && threshold.reaches(&rhs) {
                    return Err(refused());
                }
                let (lower, upper) = match (row.kind, range) {
                    (Kind::Free, _) => return Ok((None, None)),
                    (Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                    (Kind::Equal, Some(range)) if range.is_negative() => {
                        (far(&rhs, &range)?, Some(rhs))
                    }
                    (Kind::Equal, Some(range)) => (Some(rhs.clone()), far(&rhs, &range)?),
                    (Kind::Less, None) => (None, Some(rhs)),
                    (Kind::Less, Some(range)) => (far(&rhs, &range.abs().negated())?, Some(rhs)),
                    (Kind::Greater, None) => (Some(rhs), None),
                    (Kind::Greater, Some(range)) => (Some(rhs.clone()), far(&rhs, &range.abs())?),
                };

                Ok((
                    lower
                        .map(|lower| threshold.lower(&lower).ok_or_else(refused))
                        .transpose()?
                        .flatten(),
                    upper
                        .map(|upper| threshold.upper(&upper).ok_or_else(refused))
                        .transpose()?
                        .flatten(),
                ))
            })
            .collect()
    }

    /// Lowers this parsed MPS model into an unscaled exact-decimal [`core_raw::RawModel`].
    pub fn to_raw(&self) -> Result<core_raw::RawModel, MpsRawError> {
        raw::to_raw(self)
    }

    /// Lowers this parsed MPS model into a deterministically permuted [`core_raw::RawModel`].
    pub fn to_raw_permuted(&self, seed: u64) -> Result<core_raw::RawModel, MpsRawError> {
        raw::to_raw_permuted(self, seed)
    }

    /// Reconstructs a canonical `Mps` model from an unscaled [`core_raw::RawModel`].
    pub fn from_raw(model: &core_raw::RawModel) -> Result<Mps, MpsRawError> {
        raw::from_raw(model)
    }

    /// Returns a copy with constraint rows and variable columns deterministically permuted via
    /// Fisher-Yates using `seed`, preserving primary objective row identity and exact semantics.
    pub fn permute(&self, seed: PermuteSeed) -> Mps {
        permute::apply(self, seed)
    }

    fn by_row(entries: &[Entry], rows: usize) -> Vec<Option<decimal::Decimal>> {
        let mut values = vec![None; rows];

        for entry in entries {
            if let Some(value) = values.get_mut(entry.row) {
                *value = Some(entry.value.clone());
            }
        }

        values
    }
}

/// Errors returned while converting between [`Mps`] and [`core_raw::RawModel`].
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum MpsRawError {
    /// MPS parsing, bound, or row validation failure.
    #[error(transparent)]
    Mps(#[from] Error),
    /// Validation failure from [`core_raw::RawModel`].
    #[error(transparent)]
    Raw(#[from] core_raw::RawError),
    /// Multi-objective [`core_raw::RawModel`] cannot be represented as a single-sense MPS model.
    #[error("MPS conversion supports at most one objective, got {count}")]
    MultipleObjectives {
        /// Number of objectives present in the raw model.
        count: usize,
    },
    /// Decimal arithmetic overflow while computing a range width or infinity threshold.
    #[error(transparent)]
    Decimal(#[from] decimal::Error),
    /// Constraint row became infinite under the MPS infinity threshold.
    #[error("row {row} has an infinite bound under the MPS infinity threshold")]
    InfiniteRow {
        /// Offending row name.
        row: String,
    },
    /// A column appeared more than once with non-zero coefficients on the same row.
    #[error("column {column} appears twice in one row")]
    DuplicateEntry {
        /// Offending column name.
        column: String,
    },
    /// Internal row or column index out of bounds during conversion.
    #[error("the model refers to {what} {index}, which it does not have")]
    Dangling {
        /// Entity kind (`"row"` or `"column"`).
        what: &'static str,
        /// Out-of-range index.
        index: usize,
    },
}

/// Lowers a parsed [`Mps`] model into an unscaled exact-decimal [`core_raw::RawModel`].
///
/// Preserves free variable sides, exact decimal literals, `INTORG`/`INTEND` and `LI`/`UI`/`BV`
/// integrality, `OBJSENSE`, `OBJNAME` selection (or the first `N` row) and its constant offset,
/// and `RHS`/`RANGES` constraint bounds. Secondary `N` rows are ignored.
pub fn to_raw(model: &Mps) -> Result<core_raw::RawModel, MpsRawError> {
    raw::to_raw(model)
}

/// Lowers `model` into an unscaled [`core_raw::RawModel`] with constraint rows and variable columns
/// deterministically permuted via [`milp_core::clock::DeterministicRng`] seeded by `seed`.
pub fn to_raw_permuted(model: &Mps, seed: u64) -> Result<core_raw::RawModel, MpsRawError> {
    raw::to_raw_permuted(model, seed)
}

/// Reconstructs a canonical [`Mps`] model from an unscaled [`core_raw::RawModel`].
pub fn from_raw(model: &core_raw::RawModel) -> Result<Mps, MpsRawError> {
    raw::from_raw(model)
}

/// Errors returned while reading, writing, validating, or lowering an MPS model.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Filesystem or gzip I/O error.
    #[error("reading {path}: {source}")]
    Io {
        /// File path involved.
        path: String,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// Input bytes are not valid UTF-8.
    #[error("the file is not UTF-8")]
    Encoding,
    /// Syntactically invalid line in the MPS text.
    #[error("line {line}: {reason}")]
    Malformed {
        /// 1-based source line number.
        line: usize,
        /// Reason the line was rejected.
        reason: &'static str,
    },
    /// Encountered an unsupported MPS section header.
    #[error("line {line}: the {section} section is not supported")]
    Unsupported {
        /// 1-based source line number.
        line: usize,
        /// Unsupported section name.
        section: String,
    },
    /// Referenced row or column name was never declared.
    #[error("line {line}: unknown name {name:?}")]
    UnknownName {
        /// 1-based source line number.
        line: usize,
        /// Undeclared identifier.
        name: String,
    },
    /// Invalid or out-of-range decimal literal.
    #[error(transparent)]
    Decimal(#[from] decimal::Error),
    /// Direct integer lowering encountered a non-integer or out-of-`i64` decimal value.
    #[error("{value} is not an integer within i64")]
    NotInteger {
        /// Formatted offending value.
        value: String,
    },
    /// Direct integer lowering encountered an unbounded column side.
    #[error("{column} has an infinite bound")]
    Unboxed {
        /// Name of the unboxed column.
        column: String,
    },
    /// Bound line placed an infinite-magnitude value on the infeasible side of a variable.
    #[error("column {column}: a {} bound of infinite magnitude on the side it does not free", .limit.token())]
    InfiniteBound {
        /// Column name.
        column: String,
        /// Bound type.
        limit: Limit,
    },
    /// Row side placed an infinite-magnitude value where it cannot make the row free.
    #[error("row {row}: a side of infinite magnitude where it cannot be free")]
    InfiniteSide {
        /// Row name.
        row: String,
    },
    /// Ranged or constrained row became unbounded under the infinity threshold.
    #[error(
        "row {row}: a side the infinity leaves free, which the integer lowering does not carry"
    )]
    InfiniteRow {
        /// Row name.
        row: String,
    },
    /// Direct integer lowering refused a nonzero objective constant.
    #[error("the objective has a constant {value}")]
    ObjectiveConstant {
        /// Formatted constant value.
        value: String,
    },
    /// A column appeared more than once in the same row.
    #[error("column {column} appears twice in one row")]
    DuplicateEntry {
        /// Column name.
        column: String,
    },
    /// Model dimensions exceed `u32` indexing limits.
    #[error("the model is too large")]
    TooLarge,
    /// Column cannot be serialized in valid MPS syntax.
    #[error("column {column} cannot be written: {reason}")]
    Unwritable {
        /// Column name.
        column: String,
        /// Explanation.
        reason: &'static str,
    },
    /// Internal row or column index out of bounds during serialization.
    #[error("the model refers to {what} {index}, which it does not have")]
    Dangling {
        /// Entity kind (`"row"` or `"column"`).
        what: &'static str,
        /// Out-of-range index.
        index: usize,
    },
}

/// Single bound specification targeting one column in the `BOUNDS` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound {
    /// 0-based column index.
    pub column: usize,
    /// Bound type (`LO`, `UP`, `FX`, `FR`, `MI`, `PL`, `BV`, `LI`, `UI`).
    pub kind: Limit,
    /// Numeric bound value when required by `kind`.
    pub value: Option<decimal::Decimal>,
}

impl Bound {
    /// Emits canonical MPS bound lines expressing `[lower, upper]` (`None` denotes unbounded).
    pub fn boxing(
        column: usize,
        lower: Option<decimal::Decimal>,
        upper: Option<decimal::Decimal>,
    ) -> Vec<Bound> {
        let bound = |kind, value| Bound {
            column,
            kind,
            value,
        };

        match (lower, upper) {
            (None, None) => vec![bound(Limit::Free, None)],
            (Some(lower), Some(upper)) if lower == upper => {
                vec![bound(Limit::Fixed, Some(lower))]
            }
            (Some(lower), upper) => [
                Some(bound(Limit::Lower, Some(lower))),
                upper.map(|upper| bound(Limit::Upper, Some(upper))),
            ]
            .into_iter()
            .flatten()
            .collect(),
            (None, Some(upper)) => {
                vec![bound(Limit::Minus, None), bound(Limit::Upper, Some(upper))]
            }
        }
    }
}

/// Declared variable column with its marker-derived integrality kind and row entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    /// Column identifier.
    pub name: String,
    /// Integrality kind derived from `INTORG`/`INTEND` markers.
    pub kind: core_raw::RawVarKind,
    /// Sparse `(row, value)` entries in file order.
    pub entries: Vec<Entry>,
}

/// Decimal value attached to a row by its index in the `ROWS` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// 0-based index into `Mps::rows()`.
    pub row: usize,
    /// Exact decimal coefficient or right-hand-side value.
    pub value: decimal::Decimal,
}

/// Row relation type declared in the `ROWS` section (`N`, `E`, `L`, `G`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Free row (`N`); the first free row is the primary objective.
    Free,
    /// Equality constraint (`E`).
    Equal,
    /// Less-than-or-equal constraint (`L`).
    Less,
    /// Greater-than-or-equal constraint (`G`).
    Greater,
}

impl Kind {
    /// Parses a single-letter MPS row type token (`"N"`, `"E"`, `"L"`, `"G"`).
    pub fn parse(token: &str) -> Option<Kind> {
        match token {
            "N" => Some(Kind::Free),
            "E" => Some(Kind::Equal),
            "L" => Some(Kind::Less),
            "G" => Some(Kind::Greater),
            _ => None,
        }
    }

    /// Returns the canonical MPS row type token.
    pub fn token(self) -> &'static str {
        match self {
            Kind::Free => "N",
            Kind::Equal => "E",
            Kind::Less => "L",
            Kind::Greater => "G",
        }
    }
}

/// Bound modifier declared in the `BOUNDS` section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// Upper bound (`UP`).
    Upper,
    /// Lower bound (`LO`).
    Lower,
    /// Fixed value (`FX`).
    Fixed,
    /// Free / unbounded on both sides (`FR`).
    Free,
    /// Unbounded below (`MI`).
    Minus,
    /// Unbounded above (`PL`).
    Plus,
    /// Binary variable in `{0, 1}` (`BV`).
    Binary,
    /// Integer lower bound (`LI`), also marking the column integer.
    IntegerLower,
    /// Integer upper bound (`UI`), also marking the column integer.
    IntegerUpper,
}

impl Limit {
    /// Parses a two-letter MPS bound type token.
    pub fn parse(token: &str) -> Option<Limit> {
        match token {
            "UP" => Some(Limit::Upper),
            "LO" => Some(Limit::Lower),
            "FX" => Some(Limit::Fixed),
            "FR" => Some(Limit::Free),
            "MI" => Some(Limit::Minus),
            "PL" => Some(Limit::Plus),
            "BV" => Some(Limit::Binary),
            "LI" => Some(Limit::IntegerLower),
            "UI" => Some(Limit::IntegerUpper),
            _ => None,
        }
    }

    /// Returns `true` for recognized but unsupported semi-continuous / semi-integer tokens
    /// (`"SC"`, `"SI"`).
    pub fn refused(token: &str) -> bool {
        matches!(token, "SC" | "SI")
    }

    /// Returns the canonical two-letter MPS bound token.
    pub fn token(self) -> &'static str {
        match self {
            Limit::Upper => "UP",
            Limit::Lower => "LO",
            Limit::Fixed => "FX",
            Limit::Free => "FR",
            Limit::Minus => "MI",
            Limit::Plus => "PL",
            Limit::Binary => "BV",
            Limit::IntegerLower => "LI",
            Limit::IntegerUpper => "UI",
        }
    }

    /// Returns `true` if this bound type requires a numeric value field.
    pub fn valued(self) -> bool {
        matches!(
            self,
            Limit::Upper | Limit::Lower | Limit::Fixed | Limit::IntegerLower | Limit::IntegerUpper
        )
    }

    /// Returns `true` if this bound type declares the variable to be integer (`BV`, `LI`, `UI`).
    pub fn integral(self) -> bool {
        matches!(
            self,
            Limit::Binary | Limit::IntegerLower | Limit::IntegerUpper
        )
    }
}

/// Named row declaration paired with its relation kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Row identifier.
    pub name: String,
    /// Row type (`Free`, `Equal`, `Less`, `Greater`).
    pub kind: Kind,
}

/// The `ROWS`, `COLUMNS`, `RHS`, `RANGES`, and `BOUNDS` sections of an MPS file in file order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sections {
    rows: Vec<Row>,
    columns: Vec<Column>,
    rhs: Vec<Entry>,
    ranges: Vec<Entry>,
    bounds: Vec<Bound>,
}

impl Sections {
    /// Constructs a `Sections` container from its five constituent vectors.
    pub fn new(
        rows: Vec<Row>,
        columns: Vec<Column>,
        rhs: Vec<Entry>,
        ranges: Vec<Entry>,
        bounds: Vec<Bound>,
    ) -> Sections {
        Sections {
            rows,
            columns,
            rhs,
            ranges,
            bounds,
        }
    }

    /// Declared rows in file order.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Declared columns in file order.
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    /// Right-hand-side entries in file order.
    pub fn rhs(&self) -> &[Entry] {
        &self.rhs
    }

    /// Range entries in file order.
    pub fn ranges(&self) -> &[Entry] {
        &self.ranges
    }

    /// Bound records in file order.
    pub fn bounds(&self) -> &[Bound] {
        &self.bounds
    }

    pub(super) fn with_bounds(self, bounds: Vec<Bound>) -> Sections {
        Sections { bounds, ..self }
    }

    pub(super) fn drop_rhs_row(&mut self, row: usize) {
        self.rhs.retain(|entry| entry.row != row);
    }

    pub(super) fn push_row(&mut self, row: Row) -> usize {
        self.rows.push(row);
        self.rows.len() - 1
    }

    pub(super) fn push_column(&mut self, column: Column) -> usize {
        self.columns.push(column);
        self.columns.len() - 1
    }

    pub(super) fn extend_column(&mut self, index: usize, entries: impl IntoIterator<Item = Entry>) {
        if let Some(column) = self.columns.get_mut(index) {
            column.entries.extend(entries);
        }
    }

    pub(super) fn extend_rhs(&mut self, entries: impl IntoIterator<Item = Entry>) {
        self.rhs.extend(entries);
    }

    pub(super) fn extend_ranges(&mut self, entries: impl IntoIterator<Item = Entry>) {
        self.ranges.extend(entries);
    }

    pub(super) fn push_bound(&mut self, bound: Bound) {
        self.bounds.push(bound);
    }
}

/// Deterministic seed for permuting MPS row and column orderings via Fisher-Yates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PermuteSeed {
    perm_idx: u32,
    instance_hash: u64,
}

impl PermuteSeed {
    /// Creates a permutation seed from a 0-based permutation index and a 64-bit instance hash.
    pub const fn new(perm_idx: u32, instance_hash: u64) -> PermuteSeed {
        PermuteSeed {
            perm_idx,
            instance_hash,
        }
    }

    /// Computes a deterministic 64-bit FNV-1a hash from an MPS instance name.
    pub fn hash_name(name: &str) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for &byte in name.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }

        hash
    }

    /// Returns the permutation index.
    pub const fn perm_idx(self) -> u32 {
        self.perm_idx
    }

    /// Returns the 64-bit instance hash.
    pub const fn instance_hash(self) -> u64 {
        self.instance_hash
    }
}

/// Objective optimization sense (`Minimise` or `Maximise`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sense {
    /// Minimize the objective function (MPS default).
    Minimise,
    /// Maximize the objective function.
    Maximise,
}

impl Sense {
    /// Parses an `OBJSENSE` direction token (`MIN`, `MINIMIZE`, `MINIMISE`, `MAX`, `MAXIMIZE`,
    /// `MAXIMISE`).
    pub fn parse(token: &str) -> Option<Sense> {
        match token {
            "MAX" | "MAXIMIZE" | "MAXIMISE" => Some(Sense::Maximise),
            "MIN" | "MINIMIZE" | "MINIMISE" => Some(Sense::Minimise),
            _ => None,
        }
    }
}
