//! Exact `i128` LP presolve reductions and primal postsolve reconstruction.
//!
//! Applies lossless integer-arithmetic LP reductions (row and objective GCD normalization, fixed
//! and empty variables, empty/forcing/redundant rows, exact integer row singletons, continuous
//! activity bound propagation, free and inequality/dual implied-free column singletons, and
//! dominated/mergeable parallel columns) while preserving steering-side semantics, multi-objective
//! lexicographic validity on constraint reductions, and exact `i128` representability limits
//! (`Coefficient::LIMIT`, `Bounds::LIMIT`).
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::num::NonZeroU64;
use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::value;

use crate::index::Key as _;
use crate::model::{self, column, row, term};
use crate::session::snapshot;
use crate::slot;

mod aggregate;
mod parallel;
mod passes;
mod singletons;
#[cfg(test)]
mod tests;
mod working;

/// Configuration thresholds controlling exact `i128` LP presolve reductions.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresolveConfig {
    /// Maximum fixed-point outer rounds across all presolve passes.
    pub max_rounds: u32,
    /// Maximum inner passes of continuous activity bound propagation per round.
    pub activity_passes: u32,
    /// Maximum pivot multiplier `|a_e| / gcd(|a_e|, |a_{r2, e}|)` permitted when substituting
    /// a non-unit equality pivot into another constraint row.
    pub aggr_max_pivot_mult: i64,
    /// Maximum net nonzero fill-in permitted per equality aggregation substitution.
    pub aggr_max_net_fill: isize,
}

impl Default for PresolveConfig {
    fn default() -> PresolveConfig {
        PresolveConfig {
            max_rounds: 12,
            activity_passes: 4,
            aggr_max_pivot_mult: 1_024,
            aggr_max_net_fill: 16,
        }
    }
}

/// Result of running exact LP presolve on a [`model::Model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Reduced model together with its postsolve reconstruction stack.
    Presolved(Box<Presolved>),
    /// Exact `i128` infeasibility proven during presolve.
    Infeasible,
    /// Cooperative cancellation was requested via `cancel`.
    Cancelled,
}

/// Reduced column metadata emitted alongside [`Presolved::model`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReducedColumn {
    /// Column handle in the reduced model.
    pub id: column::Id,
    /// Active bounds `[lower, upper]` (or steering stand-ins on free sides).
    pub bounds: column::Bounds,
    /// Steering flags for free sides.
    pub steering: column::Steering,
    /// Reduced objective coefficient, or `None` when zero.
    pub cost: Option<term::Coefficient>,
}

/// Reduced constraint row metadata emitted alongside [`Presolved::model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedRow {
    /// Row handle in the reduced model.
    pub id: row::Id,
    /// Sorted `(reduced_column, coeff)` terms.
    pub terms: Vec<(column::Id, term::Coefficient)>,
    /// Constraint range in the reduced model.
    pub range: row::Range,
}

/// Reduced LP model and its exact [`PostsolveStack`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Presolved {
    model: model::Model,
    stack: PostsolveStack,
    stats: Stats,
    reduced_columns: Vec<ReducedColumn>,
    reduced_rows: Vec<ReducedRow>,
}

impl Presolved {
    /// Returns the reduced LP model.
    pub fn model(&self) -> &model::Model {
        &self.model
    }

    /// Returns the postsolve stack mapping reduced solutions back to original coordinates.
    pub fn stack(&self) -> &PostsolveStack {
        &self.stack
    }

    /// Returns reduction statistics gathered during presolve.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Returns metadata for each column of the reduced model when [`Stats::reduced`] is true.
    pub fn reduced_columns(&self) -> &[ReducedColumn] {
        &self.reduced_columns
    }

    /// Returns metadata for each row of the reduced model when [`Stats::reduced`] is true.
    pub fn reduced_rows(&self) -> &[ReducedRow] {
        &self.reduced_rows
    }

    /// Consumes `self` into the reduced model and postsolve stack.
    pub fn into_parts(self) -> (model::Model, PostsolveStack) {
        (self.model, self.stack)
    }
}

/// Scale reduction counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScaleStats {
    /// Greatest common divisor factored out of the objective coefficients.
    pub objective_gcd: i128,
    /// Number of constraint rows divided by a common integer factor `> 1`.
    pub gcd_scaled_rows: u32,
}

/// Constraint row elimination counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowStats {
    /// Number of empty rows eliminated.
    pub empty_rows: u32,
    /// Number of exact integer singleton rows tightened into variable bounds and dropped.
    pub singleton_rows: u32,
    /// Number of activity-redundant rows dropped.
    pub redundant_rows: u32,
    /// Number of forcing rows whose implied bound fixings eliminated the row.
    pub forcing_rows: u32,
    /// Number of continuous variable bound tightenings deduced from row activity.
    pub activity_tightenings: u32,
    /// Number of proportional parallel rows merged into a surviving row.
    pub parallel_rows: u32,
}

/// Column elimination and merge counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnStats {
    /// Number of columns fixed and substituted out.
    pub fixed_vars: u32,
    /// Number of doubly-free or implied-free column singletons substituted out of equalities.
    pub free_col_singletons: u32,
    /// Number of dual or inequality implied-free column singletons substituted out.
    pub dual_col_singletons: u32,
    /// Number of equality doubleton rows substituted out with exact bound transfer.
    pub doubletons: u32,
    /// Number of multi-term (`k >= 3`) equality aggregations substituted out.
    pub aggregations: u32,
    /// Number of parallel or dominated duplicate columns eliminated.
    pub parallel_cols: u32,
}

/// Counts of exact reductions applied during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Objective and row GCD normalization counts.
    pub scaling: ScaleStats,
    /// Constraint row elimination counts.
    pub rows: RowStats,
    /// Column substitution, fixing, and merge counts.
    pub columns: ColumnStats,
}

impl Stats {
    /// Returns `true` if presolve removed at least one row or column or scaled a line.
    pub fn reduced(&self) -> bool {
        self.scaling.objective_gcd > 1
            || self.scaling.gcd_scaled_rows > 0
            || self.columns.fixed_vars > 0
            || self.rows.empty_rows > 0
            || self.rows.singleton_rows > 0
            || self.rows.redundant_rows > 0
            || self.rows.forcing_rows > 0
            || self.rows.activity_tightenings > 0
            || self.rows.parallel_rows > 0
            || self.columns.free_col_singletons > 0
            || self.columns.dual_col_singletons > 0
            || self.columns.doubletons > 0
            || self.columns.aggregations > 0
            || self.columns.parallel_cols > 0
    }
}

/// Ordered log of reductions used to reconstruct original-model primal values and bases.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveStack {
    orig_columns: u32,
    orig_rows: u32,
    col_map: Vec<Option<column::Id>>,
    row_map: Vec<Option<row::Id>>,
    objective_gcd: i128,
    objective_offset: i128,
    objective_gcds: Vec<i128>,
    objective_offsets: Vec<i128>,
    steps: Vec<Reduction>,
}

impl PostsolveStack {
    /// Returns the column count of the original un-presolved model.
    pub fn orig_columns(&self) -> u32 {
        self.orig_columns
    }

    /// Returns the row count of the original un-presolved model.
    pub fn orig_rows(&self) -> u32 {
        self.orig_rows
    }

    /// Maps each original column slot to its reduced column handle, or `None` if eliminated.
    pub fn col_map(&self) -> &[Option<column::Id>] {
        &self.col_map
    }

    /// Maps each original row slot to its reduced row handle, or `None` if eliminated.
    pub fn row_map(&self) -> &[Option<row::Id>] {
        &self.row_map
    }

    /// Returns the positive integer divisor factored out of the reduced objective.
    pub fn objective_gcd(&self) -> i128 {
        self.objective_gcd
    }

    /// Returns the constant objective offset accumulated from eliminated variables.
    pub fn objective_offset(&self) -> i128 {
        self.objective_offset
    }

    /// Returns per-objective positive integer divisors factored out during presolve.
    pub fn objective_gcds(&self) -> &[i128] {
        &self.objective_gcds
    }

    /// Returns per-objective constant offsets accumulated from eliminated variables.
    pub fn objective_offsets(&self) -> &[i128] {
        &self.objective_offsets
    }

    /// Returns the chronological sequence of presolve reductions (reverse to postsolve).
    pub fn steps(&self) -> &[Reduction] {
        &self.steps
    }

    /// Reconstructs exact original-model primal values from a reduced-model solution slice.
    ///
    /// Preserves dyadic values for standard reductions and performs exact integer division where
    /// scaled-parallel column merges introduced integer multipliers. Returns `Err` if
    /// `reduced_primals` length does not match the reduced model's column count or if exact
    /// reconstruction overflows 384-bit arithmetic.
    pub fn restore_dyadic(
        &self,
        reduced_primals: &[value::Value],
    ) -> Result<Vec<value::Value>, PostsolveError> {
        let expected = self.col_map.iter().filter(|m| m.is_some()).count();
        if reduced_primals.len() != expected {
            return Err(PostsolveError::LengthMismatch {
                expected,
                got: reduced_primals.len(),
            });
        }

        let mut primals = vec![value::Value::ZERO; self.orig_columns as usize];
        for (orig_slot, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_col) = mapped
                && let Ok(red_slot) = usize::try_from(red_col.get())
                && let Some(val) = reduced_primals.get(red_slot)
                && let Some(dst) = primals.get_mut(orig_slot)
            {
                *dst = *val;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                Reduction::FixedVar { col, value }
                | Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = value::Value::from_i128(i128::from(*value));
                }
                Reduction::SubstitutedCol {
                    col,
                    coeff,
                    rhs,
                    terms,
                    ..
                } => {
                    let mut acc = value::Value::from_i128(i128::from(*rhs));
                    for &(other, a) in terms {
                        let other_slot = usize::try_from(other.get())
                            .map_err(|_| PostsolveError::InvalidIndex)?;
                        let x_other = *primals
                            .get(other_slot)
                            .ok_or(PostsolveError::InvalidIndex)?;
                        let term = x_other
                            .checked_mul_i128(i128::from(a.get()))
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                        acc = acc
                            .checked_sub(term)
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                    }
                    let recovered = acc
                        .checked_mul_i128(i128::from(coeff.as_i64()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = recovered;
                }
                Reduction::SubstitutedScaledCol {
                    col,
                    coeff,
                    rhs,
                    terms,
                    ..
                } => {
                    let mut acc = value::Value::from_i128(i128::from(*rhs));
                    for &(other, a) in terms {
                        let other_slot = usize::try_from(other.get())
                            .map_err(|_| PostsolveError::InvalidIndex)?;
                        let x_other = *primals
                            .get(other_slot)
                            .ok_or(PostsolveError::InvalidIndex)?;
                        let term = x_other
                            .checked_mul_i128(i128::from(a.get()))
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                        acc = acc
                            .checked_sub(term)
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                    }
                    let divided = working::div_exact_u64(acc, coeff.unsigned_abs())
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let recovered = if *coeff < 0 {
                        divided
                            .checked_mul_i128(-1)
                            .ok_or(PostsolveError::ArithmeticOverflow)?
                    } else {
                        divided
                    };
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = recovered;
                }
                Reduction::ParallelMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = value::Value::from_i128(i128::from(col_bounds.lower()));
                    let part_hi = value::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let x_col = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
                Reduction::ParallelScaledMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                    scale,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = value::Value::from_i128(i128::from(col_bounds.lower()))
                        .checked_mul_i128(i128::from(scale.get()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let part_hi = value::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let rem = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_col = working::div_exact_u64(rem, scale.get())
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
                Reduction::ParallelRowMerged { .. } => {}
            }
        }

        Ok(primals)
    }

    /// Uncrushes a reduced-model basis [`snapshot::Snapshot`] (and optional reduced primal iterate)
    /// back onto `orig_model`.
    ///
    /// Preserves exact basis cardinality (`count(Basic) == orig_model.rows()`): unmapped rows
    /// default to `Basic`, substituted column-singleton/doubleton pairs restore the eliminated
    /// structural as `Basic` and its row logical at the tight `row_side`, fixed columns restore
    /// nonbasic at their fixed bound, and parallel-merged pairs split via `reduced_primals` bound
    /// clamping when the partner is basic.
    pub fn restore_basis(
        &self,
        orig_model: &model::Model,
        reduced: &snapshot::Snapshot,
        reduced_primals: Option<&[f64]>,
    ) -> Result<snapshot::Snapshot, PostsolveError> {
        if orig_model.columns() != self.orig_columns || orig_model.rows() != self.orig_rows {
            return Err(PostsolveError::InvalidIndex);
        }
        let expected_red = self.col_map.iter().filter(|m| m.is_some()).count();
        if let Some(rp) = reduced_primals
            && rp.len() != expected_red
        {
            return Err(PostsolveError::LengthMismatch {
                expected: expected_red,
                got: rp.len(),
            });
        }

        let mut col_statuses = vec![snapshot::Status::Lower; self.orig_columns as usize];
        let mut row_statuses = vec![snapshot::Status::Basic; self.orig_rows as usize];
        let mut primals = reduced_primals.map(|_| vec![0.0_f64; self.orig_columns as usize]);

        for (orig_slot, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_col) = mapped {
                let status = reduced
                    .status(*red_col)
                    .ok_or(PostsolveError::InvalidIndex)?;
                *col_statuses
                    .get_mut(orig_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = status;
                if let (Some(rp), Some(p)) = (reduced_primals, primals.as_mut()) {
                    let red_slot =
                        usize::try_from(red_col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let val = *rp.get(red_slot).ok_or(PostsolveError::InvalidIndex)?;
                    *p.get_mut(orig_slot).ok_or(PostsolveError::InvalidIndex)? = val;
                }
            }
        }
        for (orig_r_slot, mapped) in self.row_map.iter().enumerate() {
            if let Some(red_row) = mapped {
                let status = reduced
                    .row_status(*red_row)
                    .ok_or(PostsolveError::InvalidIndex)?;
                *row_statuses
                    .get_mut(orig_r_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = status;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                Reduction::FixedVar { col, value }
                | Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let var = slot::Var::from_slot(col.get());
                    let (orig_lo, orig_hi) = orig_model
                        .boxes()
                        .get(var)
                        .map_or((0, 0), |b| (b.lower(), b.upper()));
                    let steering = orig_model
                        .column_steering()
                        .get(var)
                        .copied()
                        .unwrap_or(column::Steering::NONE);
                    let status = if !steering.lower.is_steering() && *value == orig_lo {
                        snapshot::Status::Lower
                    } else if !steering.upper.is_steering()
                        && (*value == orig_hi || steering.lower.is_steering())
                    {
                        snapshot::Status::Upper
                    } else {
                        snapshot::Status::Lower
                    };
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = status;
                    if let Some(p) = primals.as_mut() {
                        *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = *value as f64;
                    }
                }
                Reduction::SubstitutedCol {
                    col,
                    row,
                    row_side,
                    coeff,
                    rhs,
                    terms,
                } => {
                    restore_substituted_basis_col(
                        SubstitutedColSpec {
                            col: *col,
                            row: *row,
                            row_side: *row_side,
                            divisor: coeff.as_i64(),
                            rhs: *rhs,
                            terms,
                        },
                        &mut col_statuses,
                        &mut row_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::SubstitutedScaledCol {
                    col,
                    row,
                    row_side,
                    coeff,
                    rhs,
                    terms,
                } => {
                    restore_substituted_basis_col(
                        SubstitutedColSpec {
                            col: *col,
                            row: *row,
                            row_side: *row_side,
                            divisor: *coeff,
                            rhs: *rhs,
                            terms,
                        },
                        &mut col_statuses,
                        &mut row_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                } => {
                    restore_parallel_basis_pair(
                        *col,
                        *partner,
                        *partner_bounds,
                        *col_bounds,
                        1.0,
                        &mut col_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelScaledMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                    scale,
                } => {
                    restore_parallel_basis_pair(
                        *col,
                        *partner,
                        *partner_bounds,
                        *col_bounds,
                        scale.get() as f64,
                        &mut col_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelRowMerged {
                    keeper,
                    absorbed,
                    same_sign,
                    keeper_owns_lower,
                    keeper_owns_upper,
                } => {
                    let keeper_slot =
                        usize::try_from(keeper.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let absorbed_slot = usize::try_from(absorbed.get())
                        .map_err(|_| PostsolveError::InvalidIndex)?;
                    let keeper_status = *row_statuses
                        .get(keeper_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    match keeper_status {
                        snapshot::Status::Lower if !*keeper_owns_lower => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = if *same_sign {
                                snapshot::Status::Lower
                            } else {
                                snapshot::Status::Upper
                            };
                        }
                        snapshot::Status::Upper if !*keeper_owns_upper => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = if *same_sign {
                                snapshot::Status::Upper
                            } else {
                                snapshot::Status::Lower
                            };
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut all = Vec::with_capacity(col_statuses.len().saturating_add(row_statuses.len()));
        all.extend(col_statuses);
        all.extend(row_statuses);
        snapshot::Snapshot::from_statuses(orig_model, &all)
            .map_err(|_| PostsolveError::InvalidIndex)
    }
}

struct SubstitutedColSpec<'a> {
    col: column::Id,
    row: row::Id,
    row_side: RowRestSide,
    divisor: i64,
    rhs: i64,
    terms: &'a [(column::Id, term::Coefficient)],
}

fn restore_substituted_basis_col(
    spec: SubstitutedColSpec<'_>,
    col_statuses: &mut [snapshot::Status],
    row_statuses: &mut [snapshot::Status],
    primals: Option<&mut [f64]>,
) -> Result<(), PostsolveError> {
    if spec.divisor == 0 {
        return Err(PostsolveError::ArithmeticOverflow);
    }
    let col_slot = usize::try_from(spec.col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let row_slot = usize::try_from(spec.row.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    *col_statuses
        .get_mut(col_slot)
        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
    *row_statuses
        .get_mut(row_slot)
        .ok_or(PostsolveError::InvalidIndex)? = match spec.row_side {
        RowRestSide::Lower => snapshot::Status::Lower,
        RowRestSide::Upper => snapshot::Status::Upper,
    };
    if let Some(p) = primals {
        let mut acc = spec.rhs as f64;
        for &(other, a) in spec.terms {
            let other_slot =
                usize::try_from(other.get()).map_err(|_| PostsolveError::InvalidIndex)?;
            let x_other = *p.get(other_slot).ok_or(PostsolveError::InvalidIndex)?;
            acc -= x_other * (a.get() as f64);
        }
        *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = acc / (spec.divisor as f64);
    }
    Ok(())
}

fn restore_parallel_basis_pair(
    col: column::Id,
    partner: column::Id,
    partner_bounds: column::Bounds,
    col_bounds: column::Bounds,
    scale_f: f64,
    col_statuses: &mut [snapshot::Status],
    primals: Option<&mut [f64]>,
) -> Result<(), PostsolveError> {
    let partner_slot = usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let col_slot = usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let partner_status = *col_statuses
        .get(partner_slot)
        .ok_or(PostsolveError::InvalidIndex)?;
    match partner_status {
        snapshot::Status::Lower | snapshot::Status::Upper => {
            *col_statuses
                .get_mut(col_slot)
                .ok_or(PostsolveError::InvalidIndex)? = partner_status;
            if let Some(p) = primals {
                let (x_part, x_col) = if partner_status == snapshot::Status::Lower {
                    (partner_bounds.lower() as f64, col_bounds.lower() as f64)
                } else {
                    (partner_bounds.upper() as f64, col_bounds.upper() as f64)
                };
                *p.get_mut(partner_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = x_part;
                *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = x_col;
            }
        }
        snapshot::Status::Basic => {
            if let Some(p) = primals {
                let sum_val = *p.get(partner_slot).ok_or(PostsolveError::InvalidIndex)?;
                let col_lo = col_bounds.lower() as f64;
                let part_lo = partner_bounds.lower() as f64;
                let part_hi = partner_bounds.upper() as f64;
                let cand_partner = sum_val - scale_f * col_lo;
                if cand_partner <= part_hi + 1e-9 {
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
                    *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = col_lo;
                    *p.get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = cand_partner.max(part_lo);
                } else {
                    *col_statuses
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Upper;
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                    *p.get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = part_hi;
                    *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? =
                        (sum_val - part_hi) / scale_f;
                }
            } else {
                *col_statuses
                    .get_mut(col_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
            }
        }
    }
    Ok(())
}

/// Errors returned when reconstructing original-model values via [`PostsolveStack::restore_dyadic`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PostsolveError {
    /// Reduced primal vector length did not match the reduced model column count.
    #[error("reduced primal length mismatch: expected {expected}, got {got}")]
    LengthMismatch {
        /// Expected reduced column count.
        expected: usize,
        /// Supplied vector length.
        got: usize,
    },
    /// Internal reduction referenced an out-of-range column index.
    #[error("invalid column index in postsolve stack")]
    InvalidIndex,
    /// Exact 384-bit dyadic arithmetic overflowed during back-substitution.
    #[error("exact arithmetic overflow during postsolve")]
    ArithmeticOverflow,
}

/// Unit sign (`+1` or `-1`) of a substituted equality pivot coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitSign {
    /// Coefficient `+1`.
    Plus,
    /// Coefficient `-1`.
    Minus,
}

impl UnitSign {
    /// Returns `+1` for [`UnitSign::Plus`] and `-1` for [`UnitSign::Minus`].
    pub fn as_i64(self) -> i64 {
        match self {
            UnitSign::Plus => 1,
            UnitSign::Minus => -1,
        }
    }
}

/// Row bound side made tight when substituting a column singleton or equality row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRestSide {
    /// Row logical rests at its lower bound.
    Lower,
    /// Row logical rests at its upper bound.
    Upper,
}

/// Relationship between two parallel columns (`Exact` when identical, `Scaled(k)` when
/// `col = k * partner`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelKind {
    /// Identical constraint column (`col = partner`).
    Exact,
    /// Positive integer-scaled constraint column (`col = scale * partner`).
    Scaled(NonZeroU64),
}

/// Individual exact variable elimination recorded for postsolve reconstruction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Variable fixed at an exact integer value (`l == u`, forcing row, or optimal empty column).
    FixedVar {
        /// Original column handle.
        col: column::Id,
        /// Fixed integer value.
        value: i64,
    },
    /// Unit column singleton substituted out of an exact equation or tight inequality.
    SubstitutedCol {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original eliminated row handle.
        row: row::Id,
        /// Row bound side made tight by the substitution.
        row_side: RowRestSide,
        /// Sign of the coefficient on `col` (`+1` or `-1`).
        coeff: UnitSign,
        /// Right-hand side of the equation when eliminated.
        rhs: i64,
        /// Remaining `(col, coeff)` terms of the equation when eliminated.
        terms: Vec<(column::Id, term::Coefficient)>,
    },
    /// Column singleton substituted out with non-unit nonzero integer coefficient `coeff`.
    SubstitutedScaledCol {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original eliminated row handle.
        row: row::Id,
        /// Row bound side made tight by the substitution.
        row_side: RowRestSide,
        /// Nonzero integer coefficient on `col`.
        coeff: i64,
        /// Right-hand side of the equation when eliminated.
        rhs: i64,
        /// Remaining `(col, coeff)` terms of the equation when eliminated.
        terms: Vec<(column::Id, term::Coefficient)>,
    },
    /// Column fixed at a finite bound because a parallel partner dominates it.
    ParallelFixed {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original dominating partner column handle.
        partner: column::Id,
        /// Fixed integer value of `col`.
        value: i64,
    },
    /// Two equal-cost finite parallel columns merged into `partner`.
    ParallelMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
    },
    /// Two rationally aligned finite parallel columns (`col = scale * partner`) merged into
    /// `partner`.
    ParallelScaledMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
        /// Positive integer column multiplier (`A_col = scale * A_partner`).
        scale: NonZeroU64,
    },
    /// Proportional constraint row `absorbed` merged into `keeper` with tight-side ownership.
    ParallelRowMerged {
        /// Original surviving row handle.
        keeper: row::Id,
        /// Original absorbed/eliminated row handle.
        absorbed: row::Id,
        /// Whether `keeper` and `absorbed` share the same coefficient sign (`sigma_1 == sigma_2`).
        same_sign: bool,
        /// Whether `keeper` owned the active lower bound after merging.
        keeper_owns_lower: bool,
        /// Whether `keeper` owned the active upper bound after merging.
        keeper_owns_upper: bool,
    },
}

/// Runs exact `i128` LP presolve over `model`.
///
/// Multi-objective models preserve constraint reductions valid across all lexicographic
/// objectives while guarding single-objective dual reductions. If any builder limit prevents
/// constructing the reduced model, presolve fails closed by returning `model` unchanged.
pub fn presolve(model: &model::Model) -> Outcome {
    presolve_with_config(model, PresolveConfig::default(), None)
}

/// Runs exact `i128` LP presolve over `model` while cooperatively polling `cancel`.
///
/// Multi-objective models preserve constraint reductions valid across all lexicographic
/// objectives while guarding single-objective dual reductions. When `cancel` is observed as
/// `true` (relaxed ordering), stops promptly with [`Outcome::Cancelled`].
pub fn presolve_with_cancel(model: &model::Model, cancel: Option<&AtomicBool>) -> Outcome {
    presolve_with_config(model, PresolveConfig::default(), cancel)
}

/// Runs exact `i128` LP presolve over `model` with explicit [`PresolveConfig`] thresholds.
pub fn presolve_with_config(
    model: &model::Model,
    config: PresolveConfig,
    cancel: Option<&AtomicBool>,
) -> Outcome {
    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    presolve_with_clock(model, config, cancel, &mut clock)
}

/// Runs exact `i128` LP presolve over `model` with explicit [`PresolveConfig`] thresholds and
/// deterministic [`clock::DetClock`] accounting.
pub fn presolve_with_clock(
    model: &model::Model,
    config: PresolveConfig,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Outcome {
    if working::cancel_state(cancel) == working::CancelState::Cancelled {
        return Outcome::Cancelled;
    }
    let setup_ops = u64::from(model.rows()).saturating_add(u64::from(model.columns()));
    clock.record(clock::CounterFamily::Setup, setup_ops);

    if model.objectives() == 0
        || model.columns() == 0
        || model.rows() == 0
        || clock.is_frame_expired()
    {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    clock.record(clock::CounterFamily::Scan, model.nonzeros());
    if clock.is_frame_expired() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    let mut working = working::Working::from_model(model);
    match working.run(config, cancel, clock) {
        working::WorkingStatus::Infeasible => {
            record_presolve_work(clock, &working.stats);
            return Outcome::Infeasible;
        }
        working::WorkingStatus::Cancelled => {
            record_presolve_work(clock, &working.stats);
            return Outcome::Cancelled;
        }
        working::WorkingStatus::Ready => {}
    }
    record_presolve_work(clock, &working.stats);
    if !working.stats.reduced() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    match working.into_presolved(model) {
        Some(presolved) => {
            let emit_ops = presolved
                .model()
                .nonzeros()
                .saturating_add(u64::from(presolved.model().rows()))
                .saturating_add(u64::from(presolved.model().columns()));
            clock.record(clock::CounterFamily::Scan, emit_ops);
            Outcome::Presolved(Box::new(presolved))
        }
        None => Outcome::Presolved(Box::new(unchanged(model))),
    }
}

fn record_presolve_work(clock: &mut clock::DetClock, stats: &Stats) {
    let prop_ops = u64::from(stats.rows.empty_rows)
        .saturating_add(u64::from(stats.rows.singleton_rows))
        .saturating_add(u64::from(stats.rows.redundant_rows))
        .saturating_add(u64::from(stats.rows.forcing_rows))
        .saturating_add(u64::from(stats.rows.activity_tightenings))
        .saturating_add(u64::from(stats.rows.parallel_rows))
        .saturating_add(u64::from(stats.columns.fixed_vars))
        .saturating_add(u64::from(stats.columns.free_col_singletons))
        .saturating_add(u64::from(stats.columns.dual_col_singletons))
        .saturating_add(u64::from(stats.columns.doubletons))
        .saturating_add(u64::from(stats.columns.aggregations))
        .saturating_add(u64::from(stats.columns.parallel_cols))
        .saturating_add(u64::from(stats.scaling.gcd_scaled_rows));
    if prop_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, prop_ops);
    }
}

fn unchanged(model: &model::Model) -> Presolved {
    let cols = model.columns();
    let rows = model.rows();
    let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
    Presolved {
        model: model.clone(),
        stack: PostsolveStack {
            orig_columns: cols,
            orig_rows: rows,
            col_map: (0..cols).map(|slot| Some(column::Id::new(slot))).collect(),
            row_map: (0..rows).map(|slot| Some(row::Id::new(slot))).collect(),
            objective_gcd: 1,
            objective_offset: 0,
            objective_gcds: vec![1; num_objs],
            objective_offsets: vec![0; num_objs],
            steps: Vec::new(),
        },
        stats: Stats::default(),
        reduced_columns: Vec::new(),
        reduced_rows: Vec::new(),
    }
}
