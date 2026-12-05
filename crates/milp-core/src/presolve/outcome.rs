//! Presolve outcomes, reduced problem bundles, infeasibility proofs, and work counters.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.

use std::sync::Arc;

use crate::model::{column, problem, row};
use crate::presolve::{lazy, postsolve, record};
use crate::space::lazy as core_lazy;

/// Result of running primal presolve or the column reduction stage on a problem.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Presolve produced a smaller problem together with its postsolve map.
    Reduced(Reduced),
    /// Presolve proved that no feasible point satisfies the problem's rows and bounds.
    Infeasible(Infeasible),
    /// Presolve left the problem unchanged (disabled, below threshold, or no reductions found).
    Unchanged(Counts),
    /// Presolve stopped early because a caller-supplied limit or comparison room ran out;
    /// nothing partial was kept.
    Stopped(Counts),
}

impl Outcome {
    /// Returns the work and reduction counters recorded regardless of outcome.
    pub fn counts(&self) -> Counts {
        match self {
            Outcome::Reduced(reduced) => reduced.counts(),
            Outcome::Infeasible(infeasible) => infeasible.counts(),
            Outcome::Unchanged(counts) | Outcome::Stopped(counts) => *counts,
        }
    }

    /// Returns total matrix entries read and written across all passes.
    pub fn entries(&self) -> u64 {
        self.counts().entries
    }

    /// Returns total columns and column pairs compared by the column passes.
    pub fn scans(&self) -> u64 {
        self.counts().scans
    }
}

/// Reduced problem emitted by presolve, together with its postsolve map and counters.
#[derive(Clone, Debug)]
pub struct Reduced {
    problem: Arc<problem::MipProblem>,
    postsolve: Arc<postsolve::Postsolve>,
    counts: Counts,
}

impl Reduced {
    /// Returns the reduced MIP problem.
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    /// Returns the bidirectional postsolve map between original and reduced problems.
    pub fn postsolve(&self) -> &Arc<postsolve::Postsolve> {
        &self.postsolve
    }

    /// Returns the work and reduction counters recorded while building this reduction.
    pub fn counts(&self) -> Counts {
        self.counts
    }

    // The original problem's lazy families come along, each read through the postsolve; with
    // none the reduced problem is as emitted. None when the reduced problem refuses them, which a
    // family whose columns presolve kept never makes it do.
    pub(crate) fn new(
        problem: problem::MipProblem,
        postsolve: postsolve::Postsolve,
        counts: Counts,
        families: &core_lazy::Families,
    ) -> Option<Reduced> {
        let postsolve = Arc::new(postsolve);
        let problem = match families.is_empty() {
            true => problem,
            false => problem
                .with_families(core_lazy::Families::new(
                    families
                        .iter()
                        .map(|family| {
                            let reduced: Arc<dyn core_lazy::LazyFamily + Send + Sync> = Arc::new(
                                lazy::Reduced::new(Arc::clone(family), Arc::clone(&postsolve)),
                            );
                            reduced
                        })
                        .collect(),
                ))
                .ok()?,
        };

        Some(Reduced {
            problem: Arc::new(problem),
            postsolve,
            counts,
        })
    }
}

/// Proof that no point meets the problem's rows and bounds, with the reduction log and minimal
/// chain needed to replay the contradiction from the original problem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Infeasible {
    records: Vec<record::Record>,
    chain: Vec<record::Record>,
    contradiction: Contradiction,
    counts: Counts,
}

impl Infeasible {
    /// Returns every reduction record applied before the contradiction was reached.
    pub fn records(&self) -> &[record::Record] {
        &self.records
    }

    /// Returns the pruned dependency chain of records sufficient to replay the contradiction.
    pub fn chain(&self) -> &[record::Record] {
        &self.chain
    }

    /// Returns the terminal contradiction proving infeasibility.
    pub fn contradiction(&self) -> Contradiction {
        self.contradiction
    }

    /// Returns the work and reduction counters recorded before proving infeasibility.
    pub fn counts(&self) -> Counts {
        self.counts
    }

    pub(crate) fn new(
        records: Vec<record::Record>,
        chain: Vec<record::Record>,
        contradiction: Contradiction,
        counts: Counts,
    ) -> Infeasible {
        Infeasible {
            records,
            chain,
            contradiction,
            counts,
        }
    }
}

/// Terminal witness demonstrating that no feasible point satisfies the current rows and bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Contradiction {
    /// Row whose activity interval over active variable bounds misses its constraint range.
    Row(row::Id),
    /// Row whose clique-partitioned activity interval over active bounds misses its range.
    CliqueRow {
        /// Row whose clique-bounded activity is infeasible against its range.
        row: row::Id,
        /// Optional single clique witness row, or `None` when a multi-clique partition is used.
        witness: Option<row::Id>,
    },
    /// Row whose implied bound on `column` crosses the column's opposite bound.
    Column {
        /// Column whose bounds became empty.
        column: column::Id,
        /// Row implying the conflicting bound.
        row: row::Id,
    },
    /// Row whose clique-partitioned implied bound on `column` crosses the column's opposite bound.
    CliqueColumn {
        /// Column whose bounds became empty.
        column: column::Id,
        /// Row implying the conflicting clique-bounded bound.
        row: row::Id,
        /// Optional single clique witness row, or `None` when a multi-clique partition is used.
        witness: Option<row::Id>,
    },
    /// All-integer row whose right-hand range contains no multiple of its coefficient GCD.
    RowDivisor {
        /// Row with no feasible integer activity multiple.
        row: row::Id,
        /// Greatest common divisor of the row's live integer coefficients.
        divisor: u64,
    },
    /// Two parallel rows whose scaled ranges have an empty intersection.
    ParallelRows {
        /// First parallel row in the conflicting pair.
        first: row::Id,
        /// Second parallel row in the conflicting pair.
        second: row::Id,
    },
}

/// Deterministic work and reduction counters recorded by presolve or the column stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counts {
    /// Rows removed from the reduced problem.
    pub rows: u64,
    /// Columns removed from the reduced problem.
    pub columns: u64,
    /// Matrix nonzeros removed from the reduced problem.
    pub nonzeros: u64,
    /// Columns fixed to a single value (including kept singleton columns).
    pub fixed: u64,
    /// Bound-tightening steps applied.
    pub tightened: u64,
    /// Proposed transactions dropped when re-checked against updated state.
    pub dropped: u64,
    /// Presolve or dual-fixing rounds completed.
    pub rounds: u32,
    /// Total matrix entries read and written across all passes.
    pub entries: u64,
    /// Columns merged into parallel partner columns.
    pub merged: u64,
    /// Columns fixed at a bound by column dominance.
    pub dominated: u64,
    /// Columns fixed at a bound by lock-based dual fixing.
    pub dual_fixed: u64,
    /// Columns and pairs compared by column passes.
    pub scans: u64,
    /// Entries read by the column stage's initial screening pass (included in `entries`).
    pub screened: u64,
    /// Entries copied, sorted, and hashed by the column screen (unpriced diagnostic counter).
    pub hashed: u64,
    /// Free column sides given a finite bound by row activity.
    pub adopted: u64,
    /// Rows scaled by the GCD of their live integer coefficients.
    pub scaled: u64,
    /// Binary variable coefficients tightened in one-sided rows.
    pub coefficients: u64,
    /// Parallel rows merged into surviving rows.
    pub parallel_rows: u64,
    /// Continuous columns upgraded to implied-integer from defining equalities.
    pub implied_integers: u64,
    /// Implied-free unit-pivot columns eliminated via equality substitution.
    pub substituted: u64,
    /// Binary columns fixed by exact probing refutation of the opposite value.
    pub probed_fixed: u64,
    /// Column bounds tightened because both branches of a binary probe imply the bound.
    pub probed_tightened: u64,
    /// Binary equivalences and complements eliminated via probing or implication SCCs.
    pub equivalences: u64,
    /// Packing rows removed as subsumed by a live clique witness row.
    pub clique_removed: u64,
    /// Redundant single sides dropped from between-range rows.
    pub sides_dropped: u64,
}
