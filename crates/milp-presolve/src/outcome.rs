//! Presolve outcomes, reduced problem bundles, infeasibility proofs, and work counters.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::Arc;

use thiserror::Error;

use milp_core::invariant;
use milp_core::model::{column, problem, row};
use milp_core::space::lazy as core_lazy;
use milp_lp::structure as lp_structure;

use crate::{postsolve, record, scheduler};

/// Errors returned when validating or applying presolve operations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PresolveError {
    /// Problem could not be reduced due to an internal structural invariant mismatch.
    #[error("presolve invariant violation: {0}")]
    Invariant(#[from] invariant::Error),
}

/// Result of running primal presolve or the column reduction stage on a problem.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Presolve produced a smaller problem together with its postsolve map and structural store.
    Reduced(Reduced),
    /// Presolve proved that no feasible point satisfies the problem's rows and bounds.
    Infeasible(Infeasible),
    /// Presolve left the problem unchanged (disabled, below threshold, or no reductions found).
    Unchanged(Counts),
    /// Presolve stopped early because a work limit or cancellation token triggered; nothing partial
    /// was kept.
    Stopped(Stopped),
}

impl Outcome {
    /// Returns the work and reduction counters recorded regardless of outcome.
    #[must_use]
    pub fn counts(&self) -> Counts {
        match self {
            Self::Reduced(reduced) => reduced.counts(),
            Self::Infeasible(infeasible) => infeasible.counts(),
            Self::Unchanged(counts) => *counts,
            Self::Stopped(stopped) => stopped.counts(),
        }
    }

    /// Returns total matrix entries read and written across all passes.
    #[must_use]
    pub fn entries(&self) -> u64 {
        self.counts().work.entries
    }

    /// Returns total columns and column pairs compared by the column passes.
    #[must_use]
    pub fn scans(&self) -> u64 {
        self.counts().work.scans
    }
}

/// Metadata returned when presolve halts early due to cooperative cancellation or a work limit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped {
    /// Reason execution halted early.
    pub cause: scheduler::StopCause,
    /// Deterministic work counters accrued before halting.
    pub counts: Counts,
}

impl Stopped {
    /// Constructs a [`Stopped`] summary.
    #[must_use]
    pub const fn new(cause: scheduler::StopCause, counts: Counts) -> Self {
        Self { cause, counts }
    }

    /// Returns the reason presolve stopped.
    #[must_use]
    pub const fn cause(&self) -> scheduler::StopCause {
        self.cause
    }

    /// Returns the deterministic counters accrued prior to stopping.
    #[must_use]
    pub const fn counts(&self) -> Counts {
        self.counts
    }
}

/// Reduced problem emitted by presolve, together with its postsolve map, counters, and populated
/// structural store.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Reduced {
    problem: Arc<problem::MipProblem>,
    postsolve: Arc<postsolve::Postsolve>,
    counts: Counts,
    structure: lp_structure::Structure,
}

impl Reduced {
    /// Returns the reduced MIP problem.
    #[must_use]
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    /// Returns the bidirectional postsolve map between original and reduced problems.
    #[must_use]
    pub fn postsolve(&self) -> &Arc<postsolve::Postsolve> {
        &self.postsolve
    }

    /// Returns the work and reduction counters recorded while building this reduction.
    #[must_use]
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Returns the populated [`lp_structure::Structure`] store over the reduced problem.
    #[must_use]
    pub fn structure(&self) -> &lp_structure::Structure {
        &self.structure
    }

    /// Consumes this [`Reduced`] handle and returns its [`lp_structure::Structure`] store.
    #[must_use]
    pub fn into_structure(self) -> lp_structure::Structure {
        self.structure
    }

    pub(crate) fn new(
        problem: problem::MipProblem,
        postsolve: postsolve::Postsolve,
        counts: Counts,
        families: &core_lazy::Families,
        structure: lp_structure::Structure,
    ) -> Option<Self> {
        let postsolve = Arc::new(postsolve);
        let problem = match families.is_empty() {
            true => problem,
            false => problem
                .with_families(core_lazy::Families::new(
                    families
                        .iter()
                        .map(|family| {
                            let reduced: Arc<dyn core_lazy::LazyFamily + Send + Sync> =
                                Arc::new(postsolve::lazy::ReducedFamily::new(
                                    Arc::clone(family),
                                    Arc::clone(&postsolve),
                                ));
                            reduced
                        })
                        .collect(),
                ))
                .ok()?,
        };

        Some(Self {
            problem: Arc::new(problem),
            postsolve,
            counts,
            structure,
        })
    }
}

/// Proof that no point meets the problem's rows and bounds, with the reduction log and minimal
/// chain needed to replay the contradiction from the original problem.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Infeasible {
    records: Vec<record::Record>,
    chain: Vec<record::Record>,
    contradiction: Contradiction,
    counts: Counts,
}

impl Infeasible {
    /// Returns every reduction record applied before the contradiction was reached.
    #[must_use]
    pub fn records(&self) -> &[record::Record] {
        &self.records
    }

    /// Returns the pruned dependency chain of records sufficient to replay the contradiction.
    #[must_use]
    pub fn chain(&self) -> &[record::Record] {
        &self.chain
    }

    /// Returns the terminal contradiction proving infeasibility.
    #[must_use]
    pub const fn contradiction(&self) -> Contradiction {
        self.contradiction
    }

    /// Returns the work and reduction counters recorded before proving infeasibility.
    #[must_use]
    pub const fn counts(&self) -> Counts {
        self.counts
    }

    pub(crate) fn new(
        records: Vec<record::Record>,
        chain: Vec<record::Record>,
        contradiction: Contradiction,
        counts: Counts,
    ) -> Self {
        Self {
            records,
            chain,
            contradiction,
            counts,
        }
    }
}

/// Terminal witness demonstrating that no feasible point satisfies the current rows and bounds.
#[non_exhaustive]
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
    /// Both `0` and `1` branches of a binary column make `(first, second)` infeasible on `column`.
    ComplementaryPair {
        /// Binary column whose `0` and `1` branches both contradict.
        binary: column::Id,
        /// Partner column whose implied bounds cross on both binary branches.
        column: column::Id,
        /// First constraint row relating `binary` and `column`.
        first: row::Id,
        /// Second constraint row relating `binary` and `column`.
        second: row::Id,
    },
}

/// Problem-size totals recorded on [`Counts`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Totals {
    /// Rows removed from the reduced problem.
    pub rows: u64,
    /// Columns removed from the reduced problem.
    pub columns: u64,
    /// Matrix nonzeros removed from the reduced problem.
    pub nonzeros: u64,
}

/// Deterministic work and pass-effort counters recorded on [`Counts`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkCounts {
    /// Presolve or dual-fixing rounds completed.
    pub rounds: u32,
    /// Total matrix entries read and written across all passes.
    pub entries: u64,
    /// Proposed transactions dropped when re-checked against updated state.
    pub dropped: u64,
    /// Columns and pairs compared by column passes.
    pub scans: u64,
    /// Entries read by the column stage's initial screening pass (included in `entries`).
    pub screened: u64,
    /// Entries copied, sorted, and hashed by the column screen (unpriced diagnostic counter).
    pub hashed: u64,
}

/// Variable-fixing, tightening, and column-elimination counters recorded on [`Counts`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ColumnReductions {
    /// Columns fixed to a single value (including kept singleton columns).
    pub fixed: u64,
    /// Bound-tightening steps applied.
    pub tightened: u64,
    /// Columns merged into parallel partner columns.
    pub merged: u64,
    /// Columns fixed at a bound by column dominance.
    pub dominated: u64,
    /// Columns fixed at a bound by lock-based dual fixing.
    pub dual_fixed: u64,
    /// Free column sides given a finite bound by row activity.
    pub adopted: u64,
    /// Continuous columns upgraded to implied-integer from defining equalities.
    pub implied_integers: u64,
    /// Implied-free unit-pivot columns eliminated via equality substitution.
    pub substituted: u64,
}

/// Row, coefficient, clique, and probing reduction counters recorded on [`Counts`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StructureReductions {
    /// Rows scaled by the GCD of their live integer coefficients.
    pub scaled: u64,
    /// Binary variable coefficients tightened in one-sided rows.
    pub coefficients: u64,
    /// Parallel rows merged into surviving rows.
    pub parallel_rows: u64,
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

/// Deterministic work and reduction counters recorded by presolve or the column stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counts {
    /// Reduced problem size totals (`rows`, `columns`, `nonzeros`).
    pub totals: Totals,
    /// Deterministic effort and screening work counters.
    pub work: WorkCounts,
    /// Column-level fixings, tightenings, and eliminations.
    pub columns: ColumnReductions,
    /// Row, coefficient, clique, and probing structural reductions.
    pub structure: StructureReductions,
}

impl Counts {
    /// Creates zeroed [`Counts`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            totals: Totals {
                rows: 0,
                columns: 0,
                nonzeros: 0,
            },
            work: WorkCounts {
                rounds: 0,
                entries: 0,
                dropped: 0,
                scans: 0,
                screened: 0,
                hashed: 0,
            },
            columns: ColumnReductions {
                fixed: 0,
                tightened: 0,
                merged: 0,
                dominated: 0,
                dual_fixed: 0,
                adopted: 0,
                implied_integers: 0,
                substituted: 0,
            },
            structure: StructureReductions {
                scaled: 0,
                coefficients: 0,
                parallel_rows: 0,
                probed_fixed: 0,
                probed_tightened: 0,
                equivalences: 0,
                clique_removed: 0,
                sides_dropped: 0,
            },
        }
    }
}
