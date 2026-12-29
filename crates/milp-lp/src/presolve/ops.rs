//! Reversible exact undo operation definitions emitted by presolve passes.

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Interval, NonZeroCoeff};

/// One forced variable restored during [`RecoveryOp::ForcingRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForcedVar {
    /// Original column index.
    pub col: LpCol,
    /// Nonzero coefficient of `col` in the forcing row.
    pub row_coeff: NonZeroCoeff,
    /// Exact forced value.
    pub value: Coeff,
    /// Original minimization-oriented cost at the time of forcing.
    pub min_obj: Coeff,
    /// Whether this variable was not already fixed prior to forcing.
    pub was_free_to_move: bool,
    /// Active entries in rows other than the forcing row.
    pub other_entries: Vec<(LpRow, Coeff)>,
}

/// Payload for [`RecoveryOp::FixCol`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FixColOp {
    /// Fixed column.
    pub col: LpCol,
    /// Exact value assigned.
    pub value: Coeff,
    /// Minimization-oriented objective coefficient when fixed.
    pub min_obj: Coeff,
    /// Active `(row, coeff)` entries removed with `col`.
    pub col_entries: Vec<(LpRow, Coeff)>,
}

/// Payload for [`RecoveryOp::TightenBySingletonRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TightenBySingletonRowOp {
    /// Dropped singleton row index.
    pub row: LpRow,
    /// Tightened variable index.
    pub col: LpCol,
    /// Row coefficient on `col` (nonzero).
    pub coeff: NonZeroCoeff,
    /// Minimization-oriented cost of `col`.
    pub min_obj: Coeff,
    /// Other active rows incident to `col` when the singleton row was dropped.
    pub other_entries: Vec<(LpRow, Coeff)>,
    /// Tightened lower bound, if strictly raised.
    pub tightened_lo: Option<Coeff>,
    /// Tightened upper bound, if strictly lowered.
    pub tightened_hi: Option<Coeff>,
}

/// Payload for [`RecoveryOp::TightenByRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TightenByRowOp {
    /// Supporting row index.
    pub row: LpRow,
    /// Tightened variable index.
    pub col: LpCol,
    /// Supporting row coefficient on `col` (nonzero).
    pub coeff: NonZeroCoeff,
    /// Tightened side.
    pub side: BoundSide,
    /// Exact new bound on `col`.
    pub new_bound: Coeff,
    /// Minimization-oriented cost of `col`.
    pub min_obj: Coeff,
    /// Active rows other than `row` incident to `col`.
    pub other_entries: Vec<(LpRow, Coeff)>,
}

/// Payload for [`RecoveryOp::ForcingRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForcingRowOp {
    /// Forcing row index.
    pub row: LpRow,
    /// [`BoundSide::Upper`] when `act_min == row_hi` (`y_r <= 0`), [`BoundSide::Lower`] when
    /// `act_max == row_lo` (`y_r >= 0`).
    pub binding_side: BoundSide,
    /// Variables fixed by `row`.
    pub forced_vars: Vec<ForcedVar>,
}

/// Payload for [`RecoveryOp::SubstituteFreeCol`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SubstituteFreeColOp {
    /// Eliminated column index.
    pub col: LpCol,
    /// Equality row index used for elimination.
    pub row: LpRow,
    /// Coefficient of `col` in `row` (nonzero; `±1` when `col_other_entries` is non-empty).
    pub coeff: NonZeroCoeff,
    /// Right-hand side of `row`.
    pub rhs: Coeff,
    /// Minimization-oriented objective coefficient of `col`.
    pub min_obj_col: Coeff,
    /// Remaining `(col, coeff)` entries in `row`.
    pub row_entries: Vec<(LpCol, Coeff)>,
    /// Other active `(row, coeff)` entries containing `col` (empty for singleton cols).
    pub col_other_entries: Vec<(LpRow, Coeff)>,
}

/// Payload for [`RecoveryOp::Doubleton`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DoubletonOp {
    /// Eliminated equality row.
    pub row: LpRow,
    /// Eliminated column index.
    pub col_x: LpCol,
    /// Surviving column index.
    pub col_y: LpCol,
    /// Nonzero coefficient of `col_x` in `row`.
    pub coeff_x: NonZeroCoeff,
    /// Nonzero coefficient of `col_y` in `row`.
    pub coeff_y: NonZeroCoeff,
    /// Right-hand side of `row`.
    pub rhs: Coeff,
    /// Minimization-oriented objective coefficient of `col_x`.
    pub min_obj_x: Coeff,
    /// Minimization-oriented objective coefficient of `col_y`.
    pub min_obj_y: Coeff,
    /// Active `(row, coeff)` entries of `col_x` excluding `row`.
    pub x_other_entries: Vec<(LpRow, Coeff)>,
    /// Active `(row, coeff)` entries of `col_y` excluding `row`.
    pub y_other_entries: Vec<(LpRow, Coeff)>,
    /// Strictly tightened lower bound transferred from `col_x` to `col_y`, if any.
    pub tightened_lo: Option<Coeff>,
    /// Strictly tightened upper bound transferred from `col_x` to `col_y`, if any.
    pub tightened_hi: Option<Coeff>,
}

/// Payload for [`RecoveryOp::ParallelRows`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParallelRowsOp {
    /// Surviving row index.
    pub kept_row: LpRow,
    /// Dropped row index.
    pub dropped_row: LpRow,
    /// Numerator of `row_dropped / row_kept` (nonzero).
    pub num: NonZeroCoeff,
    /// Denominator of `row_dropped / row_kept` (nonzero).
    pub den: NonZeroCoeff,
    /// Whether the kept row's lower bound came strictly from `dropped_row`.
    pub took_lo_from_dropped: bool,
    /// Whether the kept row's upper bound came strictly from `dropped_row`.
    pub took_hi_from_dropped: bool,
}

/// Payload for [`RecoveryOp::ParallelCols`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParallelColsOp {
    /// Surviving column index holding merged variable `z`.
    pub kept_col: LpCol,
    /// Eliminated column index.
    pub dropped_col: LpCol,
    /// Exact nonzero integer multiplier relating `col_dropped` to `col_kept`.
    pub alpha: NonZeroCoeff,
    /// Bounds of `col_kept` immediately prior to merging.
    pub kept_orig_bounds: Interval<Coeff>,
    /// Bounds of `col_dropped` immediately prior to merging.
    pub dropped_orig_bounds: Interval<Coeff>,
}

/// Reversible exact undo record emitted by presolve passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecoveryOp {
    /// Fixed variable eliminated from all active rows.
    FixCol(FixColOp),
    /// Redundant or empty row removed with zero multiplier.
    DropRedundantRow(LpRow),
    /// Variable bound tightened from a singleton row that was subsequently dropped.
    TightenBySingletonRow(TightenBySingletonRowOp),
    /// Variable bound tightened strictly from a multi-variable row activity bound.
    TightenByRow(TightenByRowOp),
    /// Forcing row eliminated together with all variables forced to their supporting bounds.
    ForcingRow(ForcingRowOp),
    /// Free or implied-free column substituted out using an equality row.
    SubstituteFreeCol(SubstituteFreeColOp),
    /// Doubleton equality substitution `coeff_x * col_x + coeff_y * col_y = rhs` eliminating
    /// `col_x` while preserving `col_y`.
    Doubleton(DoubletonOp),
    /// Proportional or duplicate row merge where `row_dropped = (num / den) * row_kept`.
    ParallelRows(ParallelRowsOp),
    /// Proportional or duplicate column merge `z = col_kept + alpha * col_dropped`.
    ParallelCols(ParallelColsOp),
}
