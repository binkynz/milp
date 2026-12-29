//! Reversible exact undo operation definitions emitted by presolve passes.

use milp_core::domain::BoundSide;

use crate::types::{Coeff, LpCol, LpRow};

/// One forced variable restored during [`RecoveryOp::ForcingRow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForcedVar {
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
pub enum RecoveryOp {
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
}
