//! Ordered presolve reduction records, column fixing justifications, and equivalence relations.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_core::domain;
use milp_core::model::{column, row};

/// One reduction applied by presolve, in application order, together with its justification.
///
/// Primal reductions preserve every feasible point projected onto remaining columns across all
/// objective levels, holds, and tie orders. Column-stage reductions (`Dominated`, `Dual`, `Merged`,
/// and `Joined`) preserve at least one lexicographically optimal point under the model's objectives
/// and tie order.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Record {
    /// Column bound narrowed by one row's activity over active bounds.
    Tightened {
        /// Column whose bound was narrowed.
        column: column::Id,
        /// Which side of the column's bounds was tightened.
        side: domain::Side,
        /// New bound value adopted.
        value: i64,
        /// Row whose activity implied the bound.
        row: row::Id,
    },
    /// Column bound narrowed by clique-partitioned row activity over active bounds.
    CliqueTightened {
        /// Column whose bound was narrowed.
        column: column::Id,
        /// Which side of the column's bounds was tightened.
        side: domain::Side,
        /// New bound value adopted.
        value: i64,
        /// Row whose clique-partitioned activity implied the bound.
        row: row::Id,
        /// Optional single clique witness row, or `None` when a multi-clique partition is used.
        witness: Option<row::Id>,
    },
    /// Column bound narrowed because all branches of a probe imply at least this bound.
    ProbedTightened {
        /// Column whose bound was narrowed.
        column: column::Id,
        /// Which side of the column's bounds was tightened.
        side: domain::Side,
        /// New bound value adopted.
        value: i64,
        /// Column probed to justify the tightening.
        probe: column::Id,
    },
    /// Row removed because active variable bounds already satisfy its range.
    RowRemoved {
        /// Removed row identifier.
        row: row::Id,
    },
    /// Redundant single side dropped from a between-range row.
    SideDropped {
        /// Row whose redundant side was dropped.
        row: row::Id,
        /// Redundant side dropped from the row.
        side: domain::Side,
    },
    /// Binary at-most-one row removed because a live clique witness row subsumes its literals.
    CliqueSubsumedRemoved {
        /// Subsumed packing row removed.
        row: row::Id,
        /// Surviving clique witness row subsuming `row`.
        by: row::Id,
    },
    /// Row removed because clique-partitioned activity bounds already satisfy its range.
    CliqueRowRemoved {
        /// Removed row identifier.
        row: row::Id,
    },
    /// Redundant single side dropped from a between-range row using clique-partitioned bounds.
    CliqueSideDropped {
        /// Row whose redundant side was dropped.
        row: row::Id,
        /// Redundant side dropped from the row.
        side: domain::Side,
    },
    /// Row divided by the GCD of its live coefficients with integer sides rounded when all-integer.
    RowScaled {
        /// Scaled row identifier.
        row: row::Id,
        /// Positive divisor applied to the row.
        divisor: u64,
    },
    /// Binary column coefficient tightened in a one-sided row.
    CoefficientTightened {
        /// Row whose term was tightened.
        row: row::Id,
        /// Binary column whose coefficient changed.
        column: column::Id,
        /// Positive magnitude of coefficient reduction applied.
        delta: i64,
    },
    /// Binary column coefficient tightened using clique bounds in a one-sided row.
    CliqueCoefficientTightened {
        /// Row whose term was tightened.
        row: row::Id,
        /// Binary column whose coefficient changed.
        column: column::Id,
        /// Positive magnitude of coefficient reduction applied.
        delta: i64,
        /// Optional single clique witness row, or `None` when a multi-clique partition is used.
        witness: Option<row::Id>,
    },
    /// Binary column coefficient tightened using implied bounds from probing one binary column.
    ProbedCoefficientTightened {
        /// Row whose term was tightened.
        row: row::Id,
        /// Binary column whose coefficient changed.
        column: column::Id,
        /// Positive magnitude of coefficient reduction applied.
        delta: i64,
        /// Binary column probed to justify the tightened activity bound.
        probe: column::Id,
    },
    /// Parallel row merged into a surviving row with intersected range.
    RowMerged {
        /// Parallel row absorbed and removed.
        row: row::Id,
        /// Surviving row receiving the intersected range.
        into: row::Id,
    },
    /// Continuous column proven implied-integer by an equality row.
    ImpliedInteger {
        /// Continuous column upgraded to integer.
        column: column::Id,
        /// Defining equality row proving integrality.
        row: row::Id,
    },
    /// Implied-free unit-pivot column eliminated using its defining equality row.
    Substituted {
        /// Eliminated column identifier.
        column: column::Id,
        /// Defining equality row used for substitution.
        row: row::Id,
    },
    /// Implied-free scaled-pivot continuous column eliminated using its defining equality row.
    ScaledSubstituted {
        /// Eliminated continuous column identifier.
        column: column::Id,
        /// Defining equality row used for substitution.
        row: row::Id,
        /// Positive GCD-reduced pivot denominator (`denom > 1`) of the formula.
        denom: i64,
    },
    /// Degree-at-most-two continuous column eliminated by folding an inequality slack to zero.
    SlackFolded {
        /// Eliminated continuous column identifier.
        column: column::Id,
        /// One-sided inequality row folded and removed.
        row: row::Id,
        /// Positive GCD-reduced pivot denominator (`denom >= 1`) of the formula.
        denom: i64,
    },
    /// Zero-cost degree-one column eliminated by shifting its bounds into its equality row range.
    BoundSubstituted {
        /// Eliminated column identifier.
        column: column::Id,
        /// Equality row rewritten with shifted bounds.
        row: row::Id,
    },
    /// Binary column substituted out as equal to or complement of a target binary column.
    ProbedSubstituted {
        /// Eliminated binary column identifier.
        column: column::Id,
        /// Surviving binary column standing for `column`.
        target: column::Id,
        /// Whether `column` equals `target` or `1 - target`.
        relation: Relation,
    },
    /// Column fixed to a single value.
    Fixed {
        /// Fixed column identifier.
        column: column::Id,
        /// Fixed value assigned to the column.
        value: i64,
        /// Justification for fixing the column.
        fixing: Fixing,
    },
    /// Column merged into a parallel partner column carrying the run's sum.
    Merged {
        /// Column absorbed into `into`.
        column: column::Id,
        /// Partner column whose upper bound grows by `upper`.
        into: column::Id,
        /// Absorbed column's own upper bound before merging.
        upper: i64,
    },
    /// Merged column's gate row folded into the partner column's gate row.
    Joined {
        /// Gate row absorbed and removed.
        row: row::Id,
        /// Partner gate row carrying the combined constraint.
        into: row::Id,
    },
    /// Column bound narrowed across both binary branches of two complementary constraints on
    /// `(binary, column)`.
    ComplementaryTightened {
        /// Column whose bound was narrowed.
        column: column::Id,
        /// Which side of the column's bounds was tightened.
        side: domain::Side,
        /// New bound value adopted.
        value: i64,
        /// Binary column evaluated across `0` and `1`.
        binary: column::Id,
        /// First constraint row relating `binary` and `column`.
        first: row::Id,
        /// Second constraint row relating `binary` and `column`.
        second: row::Id,
    },
    /// Binary column fixed to `surviving` because `1 - surviving` yields contradictory implied
    /// bounds on `partner` under `(first, second)`.
    ComplementaryBranchEliminated {
        /// Binary column fixed to its unique feasible value.
        binary: column::Id,
        /// Surviving feasible binary value (`0` or `1`).
        surviving: i64,
        /// Partner column whose implied bounds contradicted on the eliminated branch.
        partner: column::Id,
        /// First constraint row relating `binary` and `partner`.
        first: row::Id,
        /// Second constraint row relating `binary` and `partner`.
        second: row::Id,
    },
}

/// Justification for fixing a column to a single value during presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fixing {
    /// Every feasible point takes this value because the column's lower and upper bounds coincide.
    Forced,
    /// Column appears in no standing row, objective, or tie entry, so any bound value is valid.
    Chosen,
    /// Fixing the opposite binary value reaches a contradiction under exact activity propagation.
    Probed,
    /// Another column dominates this one across all rows, objectives, and tie order, so some
    /// optimal point holds it at this bound.
    Dominated,
    /// Zero locks in the improving direction across every live row allow fixing at this bound
    /// while preserving an optimal point.
    Dual,
}

/// Equivalence relation between a substituted binary column and its surviving target.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Relation {
    /// Substituted column equals the target column (`x = y`).
    Direct,
    /// Substituted column equals the complement of the target column (`x = 1 - y`).
    Complemented,
}
