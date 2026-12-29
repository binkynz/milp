//! Reversible exact undo operation definitions emitted by presolve passes.

use milp_core::domain::{BoundSide, Interval};

use crate::engine::types::{Coeff, LpCol, LpRow};

/// One forced variable restored during [`RecoveryOp::ForcingRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForcedVar {
    /// Original column index.
    pub col: LpCol,
    /// Exact forced value.
    pub value: Coeff,
    /// Original minimization-oriented cost at the time of forcing.
    pub min_obj: Coeff,
    /// Whether this variable was not already fixed prior to forcing.
    pub was_free_to_move: bool,
    /// Active entries in rows other than the forcing row.
    pub other_entries: Vec<(LpRow, Coeff)>,
}

/// Reversible exact undo record emitted by presolve passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecoveryOp {
    /// Fixed variable eliminated from all active rows.
    FixCol {
        /// Fixed column.
        col: LpCol,
        /// Exact value assigned.
        value: Coeff,
        /// Minimization-oriented objective coefficient when fixed.
        min_obj: Coeff,
        /// Active `(row, coeff)` entries removed with `col`.
        col_entries: Vec<(LpRow, Coeff)>,
    },
    /// Redundant or empty row removed with zero multiplier.
    DropRedundantRow {
        /// Dropped row index.
        row: LpRow,
    },
    /// Variable bound tightened from a singleton row that was subsequently dropped.
    TightenBySingletonRow {
        /// Dropped singleton row index.
        row: LpRow,
        /// Tightened variable index.
        col: LpCol,
        /// Row coefficient on `col` (nonzero).
        coeff: Coeff,
        /// Minimization-oriented cost of `col`.
        min_obj: Coeff,
        /// Other active rows incident to `col` when the singleton row was dropped.
        other_entries: Vec<(LpRow, Coeff)>,
        /// Tightened lower bound, if strictly raised.
        tightened_lo: Option<Coeff>,
        /// Tightened upper bound, if strictly lowered.
        tightened_hi: Option<Coeff>,
    },
    /// Variable bound tightened strictly from a multi-variable row activity bound.
    TightenByRow {
        /// Supporting row index.
        row: LpRow,
        /// Tightened variable index.
        col: LpCol,
        /// Supporting row coefficient on `col`.
        coeff: Coeff,
        /// Tightened side.
        side: BoundSide,
        /// Exact new bound on `col`.
        new_bound: Coeff,
        /// Minimization-oriented cost of `col`.
        min_obj: Coeff,
        /// Active rows other than `row` incident to `col`.
        other_entries: Vec<(LpRow, Coeff)>,
    },
    /// Forcing row eliminated together with all variables forced to their supporting bounds.
    ForcingRow {
        /// Forcing row index.
        row: LpRow,
        /// [`BoundSide::Upper`] when `act_min == row_hi` (`y_r <= 0`), [`BoundSide::Lower`] when
        /// `act_max == row_lo` (`y_r >= 0`).
        binding_side: BoundSide,
        /// `(col, coeff)` entries of `row` at forcing time.
        row_entries: Vec<(LpCol, Coeff)>,
        /// Variables fixed by `row`.
        forced_vars: Vec<ForcedVar>,
    },
    /// Free or implied-free column substituted out using an equality row.
    SubstituteFreeCol {
        /// Eliminated column index.
        col: LpCol,
        /// Equality row index used for elimination.
        row: LpRow,
        /// Coefficient of `col` in `row` (nonzero; `±1` when `col_other_entries` is non-empty).
        coeff: Coeff,
        /// Right-hand side of `row`.
        rhs: Coeff,
        /// Minimization-oriented objective coefficient of `col`.
        min_obj_col: Coeff,
        /// Remaining `(col, coeff)` entries in `row`.
        row_entries: Vec<(LpCol, Coeff)>,
        /// Other active `(row, coeff)` entries containing `col` (empty for singleton cols).
        col_other_entries: Vec<(LpRow, Coeff)>,
    },
    /// Doubleton equality substitution `coeff_x * col_x + coeff_y * col_y = rhs` eliminating
    /// `col_x` while preserving `col_y`.
    Doubleton {
        /// Eliminated equality row.
        row: LpRow,
        /// Eliminated column index.
        col_x: LpCol,
        /// Surviving column index.
        col_y: LpCol,
        /// Nonzero coefficient of `col_x` in `row`.
        coeff_x: Coeff,
        /// Nonzero coefficient of `col_y` in `row`.
        coeff_y: Coeff,
        /// Right-hand side of `row`.
        rhs: Coeff,
        /// Minimization-oriented objective coefficient of `col_x`.
        min_obj_x: Coeff,
        /// Minimization-oriented objective coefficient of `col_y`.
        min_obj_y: Coeff,
        /// Active `(row, coeff)` entries of `col_x` excluding `row`.
        x_other_entries: Vec<(LpRow, Coeff)>,
        /// Active `(row, coeff)` entries of `col_y` excluding `row`.
        y_other_entries: Vec<(LpRow, Coeff)>,
        /// Strictly tightened lower bound transferred from `col_x` to `col_y`, if any.
        tightened_lo: Option<Coeff>,
        /// Strictly tightened upper bound transferred from `col_x` to `col_y`, if any.
        tightened_hi: Option<Coeff>,
    },
    /// Proportional or duplicate row merge where `row_dropped = (num / den) * row_kept`.
    ParallelRows {
        /// Surviving row index.
        kept_row: LpRow,
        /// Dropped row index.
        dropped_row: LpRow,
        /// Numerator of `row_dropped / row_kept`.
        num: Coeff,
        /// Denominator of `row_dropped / row_kept` (nonzero).
        den: Coeff,
        /// Whether the kept row's lower bound came strictly from `dropped_row`.
        took_lo_from_dropped: bool,
        /// Whether the kept row's upper bound came strictly from `dropped_row`.
        took_hi_from_dropped: bool,
    },
    /// Proportional or duplicate column merge `z = col_kept + alpha * col_dropped`.
    ParallelCols {
        /// Surviving column index holding merged variable `z`.
        kept_col: LpCol,
        /// Eliminated column index.
        dropped_col: LpCol,
        /// Exact nonzero integer multiplier relating `col_dropped` to `col_kept`.
        alpha: Coeff,
        /// Bounds of `col_kept` immediately prior to merging.
        kept_orig_bounds: Interval<Coeff>,
        /// Bounds of `col_dropped` immediately prior to merging.
        dropped_orig_bounds: Interval<Coeff>,
    },
}
