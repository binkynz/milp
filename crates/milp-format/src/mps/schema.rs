//! MPS section schema types: rows, columns, entries, bounds, indicators, SOS sets, sense, and
//! deterministic permutation seed.

use milp_core::problem::constraint;
use milp_core::raw as core_raw;
use milp_exact::decimal;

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
    #[must_use]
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
    #[must_use]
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
    #[must_use]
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
    #[must_use]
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
    #[must_use]
    pub fn refused(token: &str) -> bool {
        matches!(token, "SC" | "SI")
    }

    /// Returns the canonical two-letter MPS bound token.
    #[must_use]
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
    #[must_use]
    pub fn valued(self) -> bool {
        matches!(
            self,
            Limit::Upper | Limit::Lower | Limit::Fixed | Limit::IntegerLower | Limit::IntegerUpper
        )
    }

    /// Returns `true` if this bound type declares the variable to be integer (`BV`, `LI`, `UI`).
    #[must_use]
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

/// Single indicator constraint entry declared in the `INDICATORS` section.
///
/// Binds constraint row `row` so that it holds whenever binary variable `column` equals
/// `active_on` (`Zero` or `One`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Indicator {
    /// 0-based index into `Mps::rows()`.
    pub row: usize,
    /// 0-based index into `Mps::columns()` of the binary trigger variable.
    pub column: usize,
    /// Trigger value (`0` or `1`) activating `row`.
    pub active_on: constraint::ActiveOn,
}

/// Special Ordered Set classification in the `SOS` section (`S1` or `S2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SosKind {
    /// Type 1 SOS (`S1`): at most one variable in the set may take a non-zero value.
    S1,
    /// Type 2 SOS (`S2`): at most two variables in the set may take non-zero values, and if two are
    /// non-zero they must be adjacent under the ordering weights.
    S2,
}

impl SosKind {
    /// Parses a two-character MPS SOS type token (`"S1"` or `"S2"`).
    #[must_use]
    pub fn parse(token: &str) -> Option<SosKind> {
        match token {
            "S1" => Some(SosKind::S1),
            "S2" => Some(SosKind::S2),
            _ => None,
        }
    }

    /// Returns the canonical MPS SOS type token (`"S1"` or `"S2"`).
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            SosKind::S1 => "S1",
            SosKind::S2 => "S2",
        }
    }
}

/// One member `(column, weight)` inside an [`Sos`] set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SosEntry {
    /// 0-based index into `Mps::columns()`.
    pub column: usize,
    /// Optional exact decimal ordering weight.
    pub weight: Option<decimal::Decimal>,
}

/// One Special Ordered Set declaration in the MPS `SOS` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sos {
    /// Optional set name (empty if omitted).
    pub name: String,
    /// `S1` or `S2`.
    pub kind: SosKind,
    /// Optional set priority from the `S1`/`S2` header line.
    pub priority: Option<decimal::Decimal>,
    /// Member columns and weights in file order.
    pub entries: Vec<SosEntry>,
}

/// The `ROWS`, `COLUMNS`, `RHS`, `RANGES`, `BOUNDS`, `INDICATORS`, and `SOS` sections of an MPS
/// file in file order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sections {
    rows: Vec<Row>,
    columns: Vec<Column>,
    rhs: Vec<Entry>,
    ranges: Vec<Entry>,
    bounds: Vec<Bound>,
    indicators: Vec<Indicator>,
    sos: Vec<Sos>,
}

impl Sections {
    /// Constructs a `Sections` container from its five primary linear/bound vectors (with empty
    /// `indicators` and `sos`; chain [`Sections::with_indicators`] and [`Sections::with_sos`] to
    /// attach them).
    #[must_use]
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
            indicators: Vec::new(),
            sos: Vec::new(),
        }
    }

    /// Declared rows in file order.
    #[must_use]
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Declared columns in file order.
    #[must_use]
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    /// Right-hand-side entries in file order.
    #[must_use]
    pub fn rhs(&self) -> &[Entry] {
        &self.rhs
    }

    /// Range entries in file order.
    #[must_use]
    pub fn ranges(&self) -> &[Entry] {
        &self.ranges
    }

    /// Bound records in file order.
    #[must_use]
    pub fn bounds(&self) -> &[Bound] {
        &self.bounds
    }

    /// Indicator constraints from `INDICATORS` in file order.
    #[must_use]
    pub fn indicators(&self) -> &[Indicator] {
        &self.indicators
    }

    /// Special Ordered Set declarations from `SOS` in file order.
    #[must_use]
    pub fn sos(&self) -> &[Sos] {
        &self.sos
    }

    /// Returns a copy with `indicators` replaced.
    #[must_use]
    pub fn with_indicators(self, indicators: Vec<Indicator>) -> Sections {
        Sections { indicators, ..self }
    }

    /// Returns a copy with `sos` replaced.
    #[must_use]
    pub fn with_sos(self, sos: Vec<Sos>) -> Sections {
        Sections { sos, ..self }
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

    pub(super) fn flush_column_entries(&mut self, index: usize, buf: &mut Vec<Entry>) {
        if buf.is_empty() {
            return;
        }
        if let Some(column) = self.columns.get_mut(index) {
            column.entries.reserve_exact(buf.len());
            column.entries.append(buf);
        } else {
            buf.clear();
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

    pub(super) fn push_indicator(&mut self, indicator: Indicator) {
        self.indicators.push(indicator);
    }

    pub(super) fn push_sos(&mut self, sos: Sos) {
        self.sos.push(sos);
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
    #[must_use]
    pub const fn new(perm_idx: u32, instance_hash: u64) -> PermuteSeed {
        PermuteSeed {
            perm_idx,
            instance_hash,
        }
    }

    /// Computes a deterministic 64-bit FNV-1a hash from an MPS instance name.
    #[must_use]
    pub fn hash_name(name: &str) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for &byte in name.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }

        hash
    }

    /// Returns the permutation index.
    #[must_use]
    pub const fn perm_idx(self) -> u32 {
        self.perm_idx
    }

    /// Returns the 64-bit instance hash.
    #[must_use]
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
    #[must_use]
    pub fn parse(token: &str) -> Option<Sense> {
        match token {
            "MAX" | "MAXIMIZE" | "MAXIMISE" => Some(Sense::Maximise),
            "MIN" | "MINIMIZE" | "MINIMISE" => Some(Sense::Minimise),
            _ => None,
        }
    }
}
