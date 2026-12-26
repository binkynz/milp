//! Presolve outcomes, exact reduction records, contradiction witnesses, and error types.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, domain, index, invariant, problem};
use milp_model::kernel;

use super::postsolve;

/// Reason a single column was fixed during primal presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fixing {
    /// Column lower bound equaled its upper bound initially.
    FixedInitially,
    /// Fixed by an empty constraint or single-variable forcing row.
    SingletonRow,
    /// Fixed because row activity bounds left only one feasible value.
    Activity,
    /// Fixed via monotone objective and constraint lock analysis.
    Dual,
    /// Fixed by probing contradictions or common branch bounds.
    Probed,
    /// Fixed by native indicator or cardinality propagation/contraction.
    IndicatorOrCardinality,
    /// Fixed by clique/implication graph or binary SCC collapse.
    Implication,
    /// Fixed while solving a disconnected trivial block directly.
    TrivialBlock,
}

/// Binary or scalar relation asserted between two columns.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Relation {
    /// Columns are strictly equal (`target = source`).
    Equal,
    /// Binary columns are complements (`target = 1 - source`).
    Complement,
}

index::define_slot_id! {
    /// Linear row that presolve synthesized (`orig_id` and `shadow_of_indicator` absent), numbered
    /// in `BinaryEquivalent` emission order.
    pub struct SyntheticRow;
}

/// Constraint reference targeting either an original problem constraint or a synthesized row.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowRef {
    /// Constraint present in the original problem.
    Original(problem::constraint::Id),
    /// Linear row synthesized by presolve.
    Synthetic(SyntheticRow),
}

/// Step applied to a presolve-synthesized row.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyntheticRowChange {
    /// Divided by the gcd of its coefficients.
    Scaled {
        /// Exact divisor.
        gcd: u64,
    },
    /// Coefficient tightened without losing a point.
    CoefficientTightened {
        /// Column of the coefficient.
        column: problem::column::Id,
        /// Coefficient after tightening.
        coeff: i64,
    },
    /// Removed as redundant.
    Removed,
}

/// Substitution mechanism applied to a presolve-synthesized row.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyntheticSubstitutionKind {
    /// Exact defining equality substitution (`denom == 1`).
    Equality,
    /// Exact gcd-scaled continuous equality substitution (`denom > 1`).
    ScaledEquality {
        /// Exact positive integer divisor.
        denom: i64,
    },
    /// Continuous slack column folded into a one-sided bound.
    SlackFold,
    /// Singleton bound substitution preserving residual row bounds.
    BoundSingleton,
}

/// Clique of row literals, proved by one other linear row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CliqueSupport {
    /// Linear row under which no two `members` hold together.
    pub row: problem::constraint::Id,
    /// Literals of the relaxed row that the clique covers.
    pub members: Vec<kernel::structure::BinaryLiteral>,
}

/// One elementary exact reduction applied to the working problem.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Record {
    /// Column fixed cleanly to a single exact integer value.
    ColumnFixed {
        /// Original column identifier.
        column: problem::column::Id,
        /// Fixed exact integer value.
        value: i64,
        /// Justification reason.
        fixing: Fixing,
        /// Optional linear/indicator/cardinality constraint witnessing the fix.
        witness: Option<problem::constraint::Id>,
    },
    /// Column domain tightened (`lower..=upper`, with `None` denoting an open infinity side) without fixing yet.
    BoundTightened {
        /// Original column identifier.
        column: problem::column::Id,
        /// Updated finite lower bound (`None` when lower side remains open `-infinity`).
        lower: Option<i64>,
        /// Updated finite upper bound (`None` when upper side remains open `+infinity`).
        upper: Option<i64>,
        /// Justification reason.
        fixing: Fixing,
    },
    /// Parallel columns merged into a combined representative column.
    ColumnsMerged {
        /// Representative column absorbing the run.
        into: problem::column::Id,
        /// Parallel column absorbed into `into`.
        absorbed: problem::column::Id,
    },
    /// Dominated column eliminated at its non-worsening bound.
    ColumnDominated {
        /// Eliminated dominated column.
        column: problem::column::Id,
        /// Value assigned upon elimination.
        value: i64,
    },
    /// Column substituted using an exact defining equality row (`denom == 1`).
    Substituted {
        /// Eliminated column.
        column: problem::column::Id,
        /// Defining equality constraint.
        row: problem::constraint::Id,
    },
    /// Continuous column substituted via an exact gcd-scaled equality (`denom > 1`).
    ScaledSubstituted {
        /// Eliminated continuous column.
        column: problem::column::Id,
        /// Defining equality constraint.
        row: problem::constraint::Id,
        /// Exact positive integer divisor.
        denom: i64,
    },
    /// Continuous slack column eliminated by folding an equality into a bound.
    SlackFolded {
        /// Eliminated continuous column.
        column: problem::column::Id,
        /// Source equality constraint.
        row: problem::constraint::Id,
    },
    /// Column fixed via singleton-row bound substitution into objective/constraints.
    BoundSubstituted {
        /// Eliminated column.
        column: problem::column::Id,
        /// Source equality constraint.
        row: problem::constraint::Id,
    },
    /// Variable coefficient tightened cleanly on an integer column (general or unit-span).
    CoefficientTightened {
        /// Constraint modified.
        row: problem::constraint::Id,
        /// Column whose coefficient shrunk.
        column: problem::column::Id,
        /// New exact integer coefficient.
        coeff: i64,
    },
    /// Redundant row retired as already implied by column domains.
    RowRemoved {
        /// Constraint retired.
        row: problem::constraint::Id,
    },
    /// Identical/parallel row absorbed into a surviving tighter row.
    RowMerged {
        /// Surviving constraint absorbing `absorbed`.
        into: problem::constraint::Id,
        /// Retired parallel constraint.
        absorbed: problem::constraint::Id,
    },
    /// Native indicator simplified, promoted to linear, or retired.
    IndicatorReduced {
        /// Original indicator constraint.
        constraint: problem::constraint::Id,
    },
    /// Native cardinality constraint shrunk, tightened, or retired.
    CardinalityReduced {
        /// Original cardinality constraint.
        constraint: problem::constraint::Id,
    },
    /// Conditional Big-M LP shadow row materialized or tightened for an indicator.
    ShadowMaterialized {
        /// Source native indicator constraint.
        indicator: problem::constraint::Id,
        /// Magnitude of finite Big-M applied.
        big_m: i64,
    },
    /// Continuous variable promoted cleanly to integer (`a_k x_k = rhs - sum a_j x_j`).
    ImpliedInteger {
        /// Column upgraded from continuous to integer.
        column: problem::column::Id,
    },
    /// Row terms divided by their positive integer GCD.
    RowScaled {
        /// Constraint scaled.
        row: problem::constraint::Id,
        /// Positive GCD divisor applied.
        gcd: u64,
    },
    /// Binary implication/equivalence relation forced (`target = source` or complement).
    BinaryEquivalent {
        /// Eliminated binary column.
        target: problem::column::Id,
        /// Surviving representative binary column.
        source: problem::column::Id,
        /// Equivalence polarity.
        relation: Relation,
    },
    /// Non-binary column eliminated via affine binary probing relation
    /// `column = at_zero + (at_one - at_zero) * binary`.
    ProbingAggregated {
        /// Eliminated column.
        column: problem::column::Id,
        /// Probed binary column.
        binary: problem::column::Id,
        /// Exact value of `column` when `binary == 0`.
        at_zero: i64,
        /// Exact value of `column` when `binary == 1`.
        at_one: i64,
    },
    /// Column eliminated using a presolve-synthesized linear equality row.
    SyntheticSubstituted {
        /// Eliminated column.
        column: problem::column::Id,
        /// Synthesized row.
        synthetic_row: SyntheticRow,
        /// Exact substitution mechanism applied.
        kind: SyntheticSubstitutionKind,
    },
    /// Parallel row merge involving at least one presolve-synthesized linear row.
    SyntheticRowMerged {
        /// Surviving row absorbing `absorbed`.
        into: RowRef,
        /// Retired parallel row.
        absorbed: RowRef,
    },
    /// Fixed columns folded out of a linear row into its sides.
    RowFolded {
        /// Row whose fixed terms were folded.
        row: RowRef,
    },
    /// Presolve-synthesized linear row rewritten or removed; the same step on an original row has
    /// its own record.
    SyntheticRowChanged {
        /// Synthesized row.
        synthetic_row: SyntheticRow,
        /// What happened to the row.
        change: SyntheticRowChange,
    },
    /// Side of a two-sided row dropped because column domains and `cliques` imply it.
    RowSideDropped {
        /// Constraint that lost the side.
        row: problem::constraint::Id,
        /// Dropped side.
        side: domain::Side,
        /// Disjoint cliques bounding the activity of the row.
        cliques: Vec<CliqueSupport>,
    },
    /// A clique pass started here: later conflicts may rest on the implications of this model.
    CliquePassStarted,
}

impl Record {
    /// Whether this record only keeps replay exact: it removes nothing from the model and
    /// postsolve ignores it.
    #[must_use]
    pub const fn is_bookkeeping(&self) -> bool {
        matches!(
            self,
            Self::RowFolded { .. }
                | Self::SyntheticRowChanged { .. }
                | Self::RowSideDropped { .. }
                | Self::CliquePassStarted
        )
    }
}

/// Exact primal contradiction witness discovered during presolve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Contradiction {
    /// Column bounds crossed (`lower > upper`) or empty integer domain `[lo, hi]`.
    Column {
        /// Offending column.
        column: problem::column::Id,
        /// Constraint witness triggering the bound conflict, if known.
        row: Option<problem::constraint::Id>,
    },
    /// Constraint activity span disjoint from allowed range `[lower, upper]`.
    Row {
        /// Conflicting linear, synthesized, or indicator constraint.
        row: RowRef,
        /// Minimum reachable activity under active box bounds.
        least: i128,
        /// Maximum reachable activity under active box bounds.
        most: i128,
    },
    /// Native cardinality constraint infeasible under active binary domains.
    Cardinality {
        /// Conflicting cardinality constraint.
        constraint: problem::constraint::Id,
        /// Minimum reachable count.
        min_sum: u32,
        /// Maximum reachable count.
        max_sum: u32,
        /// Required rhs.
        rhs: u32,
    },
    /// Probing on a binary column or switch found both branches infeasible.
    ProbeBothInfeasible {
        /// Probed binary column.
        column: problem::column::Id,
        /// Witness on lower branch.
        low_witness: Option<problem::constraint::Id>,
        /// Witness on upper branch.
        high_witness: Option<problem::constraint::Id>,
    },
    /// Generalized cardinality covering refutation proved `sum u_s <= K` cannot cover row.
    DisjunctiveCover {
        /// Conflicting target constraint.
        row: problem::constraint::Id,
        /// Maximum covering budget `K` permitted on switch group.
        budget_k: u32,
        /// Worst reachable activity summing baseline + top-`K` deltas.
        reachable_bound: i128,
    },
}

/// Reason a branch-value probe concluded.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProbeVerdict {
    /// Branch remained feasible under finite-work propagation.
    Feasible,
    /// Branch hit a deterministic conflict and refuted `column = value`.
    Infeasible,
    /// Probing halted early upon deterministic work/cancel limit.
    Interrupted,
}

/// Summary observation recorded from probing one binary literal branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeObservation {
    /// Probed column slot in the original problem (`u32`).
    pub column: u32,
    /// Branched integer value (`0` or `1`).
    pub value: i64,
    /// Branch outcome classification.
    pub verdict: ProbeVerdict,
    /// Column bound implications learned along this branch `(col_slot, side, value)`.
    pub implied: Vec<(u32, milp_core::domain::Side, i64)>,
}

/// Summary reduction counters for native indicator, cardinality, and shadow rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpecialCounts {
    /// Native indicators simplified, promoted, or retired.
    pub indicators_reduced: usize,
    /// Native cardinalities tightened or retired.
    pub cardinalities_reduced: usize,
    /// Big-M LP shadow rows materialized or strengthened.
    pub shadows_materialized: usize,
}

/// Summary reduction counters collected across presolve rounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counts {
    /// Presolve passes executed.
    pub rounds: usize,
    /// Columns fixed, merged, substituted, or eliminated.
    pub cols_removed: usize,
    /// Constraints retired or merged.
    pub rows_removed: usize,
    /// Bounds tightened without eliminating the column.
    pub bounds_tightened: usize,
    /// Coefficients tightened cleanly.
    pub coeffs_tightened: usize,
    /// Native indicator, cardinality, and shadow reduction counters.
    pub special: SpecialCounts,
    /// Disconnected trivial blocks solved directly.
    pub trivial_blocks_solved: usize,
    /// Probing pairs evaluated.
    pub columns_probed: usize,
    /// Branch refutations & cardinality cover deductions triggered.
    pub probing_fixings: usize,
    /// Cliques extracted across linear and cardinality constraints.
    pub cliques_extracted: usize,
    /// Deterministic work ticks elapsed during presolve.
    pub work_sub_ticks: u64,
}

/// Disconnected component analysis summary recorded when decomposing blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentReport {
    /// Total disconnected blocks discovered.
    pub total_components: usize,
    /// Trivial blocks solved completely by exact LP-free solvers.
    pub solved_trivial: usize,
}

/// Result of reducing a [`problem::Problem`] with [`super::Presolve`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Reduced {
    /// Exact reduced problem sent downstream to LP/MIP solving.
    pub problem: problem::Problem,
    /// Bidirectional postsolve map restoring original primal solutions and crushing rays.
    pub postsolve: postsolve::Postsolve,
    /// Extracted root cliques, implications, VUBs, and global lock table.
    pub structure: kernel::structure::Structure,
    /// Branch-value probe observations preserved for downstream learning.
    pub probe_observations: Vec<ProbeObservation>,
    /// Ordered exact log of applied reductions.
    pub records: Vec<Record>,
    /// Quantitative summary statistics.
    pub counts: Counts,
    /// Disconnected block decomposition report.
    pub components: ComponentReport,
}

/// Result status returned when deterministic budget or cancellation interrupted presolve.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Stopped {
    /// Underlying stop trigger (`WorkLimit`, `Cancelled`, etc.).
    pub reason: clock::StopReason,
    /// Best reduced problem built cleanly without rollback when partial retention is enabled.
    pub partial: Reduced,
}

/// Complete outcome returned by primal presolve execution.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Problem could not be reduced further or presolve was disabled.
    Unchanged {
        /// Identity postsolve.
        postsolve: Box<postsolve::Postsolve>,
        /// Initial structural metadata extracted prior to returning unchanged.
        structure: Box<kernel::structure::Structure>,
        /// Summary counters.
        counts: Counts,
    },
    /// At least one reduction simplified the problem cleanly.
    Reduced(Box<Reduced>),
    /// Problem proved primal infeasible with exact witness.
    Infeasible {
        /// Exact contradiction witness.
        contradiction: Contradiction,
        /// Partial reduction history leading to witness.
        records: Vec<Record>,
        /// Summary counters.
        counts: Counts,
    },
    /// Stopped prematurely by deterministic frame limit or cancellation token.
    Stopped(Box<Stopped>),
}

/// Failure executing primal presolve due to invalid model limits or internal invariant.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PresolveError {
    /// Model failed validation or reduced problem rebuild checks.
    #[error("presolve model construction failed: {0}")]
    ModelBuild(#[from] problem::builder::Error),
    /// Problem failed domain bounds checks.
    #[error("presolve domain error: {0}")]
    Domain(#[from] milp_core::domain::DomainError),
    /// Problem construction invariant failed.
    #[error("presolve problem error: {0}")]
    Problem(#[from] problem::Error),
    /// Arithmetic overflowed exact `i128` limits during normalization.
    #[error("exact i128 arithmetic overflowed during presolve")]
    ArithmeticOverflow,
    /// Unexpected internal invariant violation.
    #[error("presolve internal invariant failed: {0}")]
    Invariant(#[from] invariant::Error),
}
