//! Canonical integer linear / mixed-integer program instance representation.

use std::path::Path;

use crate::mps;

/// Canonical integer LP/MILP problem with named columns, linear constraints, and objectives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Problem name.
    pub name: String,
    /// Variables in column index order.
    pub columns: Vec<Column>,
    /// Linear constraints in row index order.
    pub rows: Vec<Row>,
    /// Linear objectives (the first is the primary objective).
    pub objectives: Vec<Objective>,
}

impl Instance {
    /// Creates an empty instance with the given `name`.
    pub fn new(name: impl Into<String>) -> Instance {
        Instance {
            name: name.into(),
            columns: Vec::new(),
            rows: Vec::new(),
            objectives: Vec::new(),
        }
    }

    /// Reads an MPS file from `path` and lowers it directly to an integer [`Instance`].
    pub fn read(path: &Path) -> Result<Instance, mps::Error> {
        mps::Mps::read(path)?.instance()
    }

    /// Appends a column with `[lower, upper]` bounds and `kind`, returning its 0-based index.
    pub fn column(&mut self, name: impl Into<String>, lower: i64, upper: i64, kind: Kind) -> u32 {
        let column = u32::try_from(self.columns.len()).unwrap_or(u32::MAX);

        self.columns.push(Column {
            name: name.into(),
            lower,
            upper,
            kind,
        });
        column
    }

    /// Appends a constraint row with sorted `terms` and `range`.
    pub fn row(
        &mut self,
        name: impl Into<String>,
        terms: impl IntoIterator<Item = Term>,
        range: Range,
    ) {
        let mut terms: Vec<Term> = terms.into_iter().collect();
        if !terms.is_sorted_by_key(|term| term.column) {
            terms.sort_by_key(|term| term.column);
        }

        self.rows.push(Row {
            name: name.into(),
            terms,
            range,
        });
    }

    /// Appends a linear objective with sorted `terms`.
    pub fn objective(&mut self, name: impl Into<String>, terms: impl IntoIterator<Item = Term>) {
        let mut terms: Vec<Term> = terms.into_iter().collect();
        if !terms.is_sorted_by_key(|term| term.column) {
            terms.sort_by_key(|term| term.column);
        }

        self.objectives.push(Objective {
            name: name.into(),
            terms,
        });
    }

    /// Total number of stored nonzero entries across all constraint rows.
    pub fn nonzeros(&self) -> usize {
        self.rows.iter().map(|row| row.terms.len()).sum()
    }
}

/// Variable column specification with finite integer bounds and integrality kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    /// Column name.
    pub name: String,
    /// Lower bound.
    pub lower: i64,
    /// Upper bound.
    pub upper: i64,
    /// Variable integrality kind.
    pub kind: Kind,
}

/// Integrality domain of a variable column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Continuous real-valued variable.
    Continuous,
    /// Integer-valued variable.
    Integer,
}

/// Linear constraint row with sorted column terms and right-hand-side range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Row name.
    pub name: String,
    /// Nonzero linear terms sorted by column index.
    pub terms: Vec<Term>,
    /// Right-hand-side constraint sense and bounds.
    pub range: Range,
}

/// Linear objective function with sorted column terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    /// Objective name.
    pub name: String,
    /// Nonzero cost terms sorted by column index.
    pub terms: Vec<Term>,
}

/// Single `(column, value)` linear term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term {
    /// 0-based column index.
    pub column: u32,
    /// Integer coefficient.
    pub value: i64,
}

/// Linear constraint right-hand-side bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Range {
    /// Equality constraint `a^T x == rhs`.
    Equal(i64),
    /// Lower-bounded constraint `a^T x >= lhs`.
    AtLeast(i64),
    /// Upper-bounded constraint `a^T x <= rhs`.
    AtMost(i64),
    /// Two-sided ranged constraint `lower <= a^T x <= upper`.
    Between {
        /// Lower right-hand side.
        lower: i64,
        /// Upper right-hand side.
        upper: i64,
    },
}
