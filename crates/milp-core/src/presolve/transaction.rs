//! Represent pass proposals as guarded transactions with preconditions, because passes read a shared view and the working core validates each change before committing it.

use crate::model::{column, row};
use crate::presolve::{outcome, record};

// One candidate's reductions: what they rest on, the changes in order, and the entries the pass
// read to find them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Transaction {
    conditions: Vec<Condition>,
    changes: Vec<Change>,
    entries: u64,
}

impl Transaction {
    pub(crate) fn new(
        conditions: Vec<Condition>,
        changes: Vec<Change>,
        entries: u64,
    ) -> Transaction {
        Transaction {
            conditions,
            changes,
            entries,
        }
    }

    pub(crate) fn conditions(&self) -> &[Condition] {
        &self.conditions
    }

    pub(crate) fn changes(&self) -> &[Change] {
        &self.changes
    }

    pub(crate) fn entries(&self) -> u64 {
        self.entries
    }
}

// One change a pass proposes: a column's bound narrowed by a row, a row the boxes alone meet
// removed, a row scaled by the GCD of its live integer coefficients, a binary column's
// coefficient tightened in a one-sided row, a parallel row merged into a survivor, a continuous
// column upgraded to implied-integer from an equality row, an implied-free unit-pivot column
// substituted out using its defining equality row, a column that meets no row and ranks nothing
// given one value of its box, the proof that no point meets the rows; and, from the column passes
// alone, a dominated column held at its lower bound, a column dual-fixed at a bound by zero locks,
// a column merged into one equal to it, and a merged column's own gate row added into the gate row
// of the column that stands for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Change {
    Tighten {
        column: column::Id,
        side: record::Side,
        value: i64,
        row: row::Id,
    },
    CliqueTighten {
        column: column::Id,
        side: record::Side,
        value: i64,
        row: row::Id,
        witness: Option<row::Id>,
    },
    ProbeTighten {
        column: column::Id,
        side: record::Side,
        value: i64,
        probe: column::Id,
    },
    ProbeFix {
        column: column::Id,
        value: i64,
    },
    Remove(row::Id),
    DropSide {
        row: row::Id,
        side: record::Side,
    },
    CliqueSubsumedRemove {
        row: row::Id,
        by: row::Id,
    },
    CliqueRowRemove {
        row: row::Id,
    },
    CliqueDropSide {
        row: row::Id,
        side: record::Side,
    },
    ScaleRow {
        row: row::Id,
        divisor: u64,
    },
    TightenCoefficient {
        row: row::Id,
        column: column::Id,
        delta: i64,
    },
    CliqueCoefficientTighten {
        row: row::Id,
        column: column::Id,
        delta: i64,
        witness: Option<row::Id>,
    },
    ProbedCoefficientTighten {
        row: row::Id,
        column: column::Id,
        delta: i64,
        probe: column::Id,
    },
    MergeRow {
        row: row::Id,
        into: row::Id,
    },
    ImpliedInteger {
        column: column::Id,
        row: row::Id,
    },
    Substitute {
        column: column::Id,
        row: row::Id,
    },
    BoundSubstitute {
        column: column::Id,
        row: row::Id,
    },
    ProbeSubstitute {
        column: column::Id,
        target: column::Id,
        relation: record::Relation,
    },
    Choose {
        column: column::Id,
        value: i64,
    },
    Infeasible(outcome::Contradiction),
    Dominate {
        column: column::Id,
        value: i64,
    },
    DualFix {
        column: column::Id,
        value: i64,
    },
    Merge {
        column: column::Id,
        into: column::Id,
    },
    Join {
        row: row::Id,
        into: row::Id,
        gate: column::Id,
    },
}

// What a transaction read that must still hold when the core applies it: a row still standing,
// or a column still in no standing row and not yet at one value. A box only ever narrows here and
// every derivation is monotone in the boxes, so a bound read from a wider box is still implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Condition {
    Live(row::Id),
    Empty(column::Id),
}
