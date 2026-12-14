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

/// Mutable presolve workspace, state records, and reduced model emission.
///
/// # References
///
/// - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
/// - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
mod working {
    use std::cmp::Ordering;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    use milp_core::clock;
    use milp_exact::{value, wide};

    use crate::index::Key as _;
    use crate::model::{self, builder, column, objective, row, term};
    use crate::{presolve, slot};

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum CancelState {
        Running,
        Cancelled,
    }

    #[inline]
    pub(super) fn cancel_state(cancel: Option<&AtomicBool>) -> CancelState {
        if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
            CancelState::Cancelled
        } else {
            CancelState::Running
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum EntityStatus {
        Alive,
        Eliminated,
    }

    impl EntityStatus {
        #[inline]
        pub(super) const fn is_alive(self) -> bool {
            matches!(self, EntityStatus::Alive)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum SideFreedom {
        Bounded,
        Steered,
    }

    impl SideFreedom {
        #[inline]
        pub(super) const fn join(self, role: column::SideRole) -> Self {
            if role.is_steering() {
                SideFreedom::Steered
            } else {
                self
            }
        }

        #[inline]
        pub(super) const fn is_bounded(self) -> bool {
            matches!(self, SideFreedom::Bounded)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum StrictBounds {
        Valid,
        Infeasible,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum WorkingStatus {
        Ready,
        Infeasible,
        Cancelled,
    }

    #[derive(Clone, Copy)]
    pub(super) struct ColState {
        pub(super) lower: i64,
        pub(super) upper: i64,
        pub(super) steering: column::Steering,
        pub(super) cost: i128,
        pub(super) status: EntityStatus,
    }

    #[derive(Clone)]
    pub(super) struct RowState {
        pub(super) lower: Option<i64>,
        pub(super) upper: Option<i64>,
        pub(super) status: EntityStatus,
        pub(super) entries: Vec<(u32, i64)>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum PendingFixes {
        Needed,
        Clear,
    }

    pub(super) struct Working {
        pub(super) cols: Vec<ColState>,
        pub(super) rows: Vec<RowState>,
        pub(super) col_rows: Vec<Vec<u32>>,
        pub(super) col_deg: Vec<u32>,
        pub(super) steps: Vec<presolve::Reduction>,
        pub(super) obj_offset: i128,
        pub(super) obj_gcd: i128,
        pub(super) extra_costs: Vec<Vec<i128>>,
        pub(super) extra_offsets: Vec<i128>,
        pub(super) extra_gcds: Vec<i128>,
        pub(super) stats: presolve::Stats,
        pub(super) pending_fixes: PendingFixes,
    }

    impl Working {
        pub(super) fn from_model(model: &model::Model) -> Working {
            let num_cols = model.columns() as usize;
            let num_rows = model.rows() as usize;
            let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
            let mut cols = Vec::with_capacity(num_cols);
            for slot in 0..model.columns() {
                let var = slot::Var::from_slot(slot);
                let (lower, upper) = model
                    .boxes()
                    .get(var)
                    .map_or((0, 0), |b| (b.lower(), b.upper()));
                let steering = model
                    .column_steering()
                    .get(var)
                    .copied()
                    .unwrap_or(column::Steering::NONE);
                cols.push(ColState {
                    lower,
                    upper,
                    steering,
                    cost: 0,
                    status: EntityStatus::Alive,
                });
            }
            if let Some(obj) = model.objective(objective::Id::new(0)) {
                for &(var, cost) in obj {
                    if let Some(col) = cols.get_mut(var.slot()) {
                        col.cost = i128::from(cost);
                    }
                }
            }
            let mut extra_costs = vec![vec![0_i128; num_cols]; num_objs.saturating_sub(1)];
            for (extra_idx, row_costs) in extra_costs.iter_mut().enumerate() {
                let obj_slot = u32::try_from(extra_idx + 1).unwrap_or(u32::MAX);
                if let Some(obj) = model.objective(objective::Id::new(obj_slot)) {
                    for &(var, cost) in obj {
                        if let Some(dst) = row_costs.get_mut(var.slot()) {
                            *dst = i128::from(cost);
                        }
                    }
                }
            }
            let extra_len = num_objs.saturating_sub(1);

            let mut rows = Vec::with_capacity(num_rows);
            let mut col_rows = vec![Vec::new(); num_cols];
            let mut col_deg = vec![0_u32; num_cols];
            for r_slot in 0..model.rows() {
                let row_id = slot::Row::from_slot(r_slot);
                let clipped = model.ranges().get(row_id).copied();
                let (lower, upper) = match clipped {
                    Some(c) => {
                        let st = c.steering();
                        let wr = c.written();
                        let lo = if st.lower.is_steering() {
                            wr.lower
                        } else {
                            Some(c.lower())
                        };
                        let hi = if st.upper.is_steering() {
                            wr.upper
                        } else {
                            Some(c.upper())
                        };
                        (lo, hi)
                    }
                    None => (Some(0), Some(0)),
                };
                let mut entries = Vec::new();
                if let Some(line) = model.by_row().line(r_slot) {
                    for (var, coeff) in line {
                        let c_slot = u32::try_from(var.slot()).unwrap_or(u32::MAX);
                        entries.push((c_slot, coeff));
                    }
                }
                if !entries.is_sorted_by(|a, b| a.0 < b.0) {
                    entries.sort_unstable_by_key(|&(c, _)| c);
                }
                for &(c_slot, coeff) in &entries {
                    if coeff != 0 {
                        if let Some(list) = col_rows.get_mut(c_slot as usize) {
                            list.push(r_slot);
                        }
                        if let Some(deg) = col_deg.get_mut(c_slot as usize) {
                            *deg = deg.saturating_add(1);
                        }
                    }
                }
                rows.push(RowState {
                    lower,
                    upper,
                    status: EntityStatus::Alive,
                    entries,
                });
            }

            Working {
                cols,
                rows,
                col_rows,
                col_deg,
                steps: Vec::new(),
                obj_offset: 0,
                obj_gcd: 1,
                extra_costs,
                extra_offsets: vec![0_i128; extra_len],
                extra_gcds: vec![1_i128; extra_len],
                stats: presolve::Stats::default(),
                pending_fixes: PendingFixes::Needed,
            }
        }

        #[inline]
        pub(super) fn num_objectives(&self) -> usize {
            self.extra_costs.len().saturating_add(1)
        }

        #[inline]
        pub(super) fn is_single_objective(&self) -> bool {
            self.extra_costs.is_empty()
        }

        #[inline]
        pub(super) fn col_cost(&self, obj_idx: usize, col_idx: usize) -> i128 {
            if obj_idx == 0 {
                self.cols.get(col_idx).map_or(0, |c| c.cost)
            } else {
                self.extra_costs
                    .get(obj_idx - 1)
                    .and_then(|row| row.get(col_idx))
                    .copied()
                    .unwrap_or(0)
            }
        }

        #[inline]
        pub(super) fn set_col_cost(&mut self, obj_idx: usize, col_idx: usize, value: i128) {
            if obj_idx == 0 {
                if let Some(col) = self.cols.get_mut(col_idx) {
                    col.cost = value;
                }
            } else if let Some(dst) = self
                .extra_costs
                .get_mut(obj_idx - 1)
                .and_then(|row| row.get_mut(col_idx))
            {
                *dst = value;
            }
        }

        #[inline]
        pub(super) fn zero_col_all_costs(&mut self, col_idx: usize) {
            if let Some(col) = self.cols.get_mut(col_idx) {
                col.cost = 0;
            }
            for row in &mut self.extra_costs {
                if let Some(dst) = row.get_mut(col_idx) {
                    *dst = 0;
                }
            }
        }

        #[inline]
        pub(super) fn first_nonzero_cost(&self, col_idx: usize) -> i128 {
            let primary = self.col_cost(0, col_idx);
            if primary != 0 {
                return primary;
            }
            for row in &self.extra_costs {
                let val = row.get(col_idx).copied().unwrap_or(0);
                if val != 0 {
                    return val;
                }
            }
            0
        }

        pub(super) fn eliminate_row(&mut self, r_idx: usize) {
            let Some(row) = self.rows.get_mut(r_idx) else {
                return;
            };
            if !row.status.is_alive() {
                return;
            }
            row.status = EntityStatus::Eliminated;
            for &(c_u32, a) in &row.entries {
                if a != 0
                    && self
                        .cols
                        .get(c_u32 as usize)
                        .is_some_and(|c| c.status.is_alive())
                    && let Some(deg) = self.col_deg.get_mut(c_u32 as usize)
                {
                    *deg = deg.saturating_sub(1);
                }
            }
        }

        fn row_elimination_count(stats: &presolve::Stats) -> u64 {
            u64::from(stats.rows.empty_rows)
                .saturating_add(u64::from(stats.rows.singleton_rows))
                .saturating_add(u64::from(stats.rows.redundant_rows))
                .saturating_add(u64::from(stats.rows.forcing_rows))
                .saturating_add(u64::from(stats.rows.parallel_rows))
                .saturating_add(u64::from(stats.columns.free_col_singletons))
                .saturating_add(u64::from(stats.columns.dual_col_singletons))
                .saturating_add(u64::from(stats.columns.doubletons))
                .saturating_add(u64::from(stats.columns.aggregations))
        }

        pub(super) fn run(
            &mut self,
            config: presolve::PresolveConfig,
            cancel: Option<&AtomicBool>,
            clock: &mut clock::DetClock,
        ) -> WorkingStatus {
            let gcd_scan = self.reduce_row_gcds();
            if gcd_scan > 0 {
                clock.record(clock::CounterFamily::Scan, gcd_scan);
            }
            if cancel_state(cancel) == CancelState::Cancelled {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                return WorkingStatus::Ready;
            }

            let mut last_row_elims = 0_u64;
            for round in 0..config.max_rounds {
                if clock.is_frame_expired() {
                    break;
                }
                let before = self.stats;
                if self.pending_fixes == PendingFixes::Needed {
                    self.pending_fixes = PendingFixes::Clear;
                    let (fix_status, fix_scan) = self.fix_initially_fixed_vars();
                    if fix_scan > 0 {
                        clock.record(clock::CounterFamily::Scan, fix_scan);
                    }
                    if fix_status == WorkingStatus::Infeasible {
                        return WorkingStatus::Infeasible;
                    }
                    if cancel_state(cancel) == CancelState::Cancelled {
                        return WorkingStatus::Cancelled;
                    }
                    if clock.is_frame_expired() {
                        break;
                    }
                }

                let (row_status, row_scan) = self.process_rows();
                if row_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, row_scan);
                }
                if row_status == WorkingStatus::Infeasible {
                    return WorkingStatus::Infeasible;
                }
                if cancel_state(cancel) == CancelState::Cancelled {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }

                let free_scan = self.eliminate_free_col_singletons();
                if free_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, free_scan);
                }
                if cancel_state(cancel) == CancelState::Cancelled {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }

                if self.is_single_objective() {
                    let ineq_scan = self.eliminate_inequality_col_singletons();
                    if ineq_scan > 0 {
                        clock.record(clock::CounterFamily::Scan, ineq_scan);
                    }
                    if cancel_state(cancel) == CancelState::Cancelled {
                        return WorkingStatus::Cancelled;
                    }
                    if clock.is_frame_expired() {
                        break;
                    }
                }

                let prop_status =
                    self.propagate_activity_bounds(config.activity_passes, cancel, clock);
                if prop_status == WorkingStatus::Infeasible {
                    return WorkingStatus::Infeasible;
                }
                if prop_status == WorkingStatus::Cancelled
                    || cancel_state(cancel) == CancelState::Cancelled
                {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }

                let par_row_status = self.reduce_parallel_rows(cancel, clock);
                if par_row_status == WorkingStatus::Infeasible {
                    return WorkingStatus::Infeasible;
                }
                if par_row_status == WorkingStatus::Cancelled
                    || cancel_state(cancel) == CancelState::Cancelled
                {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }

                let curr_row_elims = Working::row_elimination_count(&self.stats);
                if round == 0 || curr_row_elims > last_row_elims {
                    let empty_scan = self.eliminate_empty_cols();
                    if empty_scan > 0 {
                        clock.record(clock::CounterFamily::Scan, empty_scan);
                    }
                    if self.is_single_objective() && !clock.is_frame_expired() {
                        let dual_scan = self.dual_fix_cols();
                        if dual_scan > 0 {
                            clock.record(clock::CounterFamily::Scan, dual_scan);
                        }
                        if !clock.is_frame_expired() {
                            let par_scan = self.reduce_parallel_cols();
                            if par_scan > 0 {
                                clock.record(clock::CounterFamily::Scan, par_scan);
                            }
                        }
                    }
                    last_row_elims = Working::row_elimination_count(&self.stats);
                }
                if cancel_state(cancel) == CancelState::Cancelled {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }

                let aggr_status = self.aggregate_equalities(config, cancel, clock);
                if aggr_status == WorkingStatus::Infeasible {
                    return WorkingStatus::Infeasible;
                }
                if aggr_status == WorkingStatus::Cancelled
                    || cancel_state(cancel) == CancelState::Cancelled
                {
                    return WorkingStatus::Cancelled;
                }

                if self.stats == before || clock.is_frame_expired() {
                    break;
                }
            }

            if !clock.is_frame_expired() {
                let obj_scan = self.reduce_objective_gcd();
                if obj_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, obj_scan);
                }
            }
            WorkingStatus::Ready
        }

        pub(super) fn row_activity(&self, entries: &[(u32, i64)]) -> Option<Activity> {
            let mut min = 0_i128;
            let mut max = 0_i128;
            let mut lower_freedom = SideFreedom::Bounded;
            let mut upper_freedom = SideFreedom::Bounded;
            for &(c_u32, a) in entries {
                let col = self.cols.get(c_u32 as usize)?;
                if a > 0 {
                    lower_freedom = lower_freedom.join(col.steering.lower);
                    upper_freedom = upper_freedom.join(col.steering.upper);
                    min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                    max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                } else if a < 0 {
                    lower_freedom = lower_freedom.join(col.steering.upper);
                    upper_freedom = upper_freedom.join(col.steering.lower);
                    min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                    max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                }
            }
            Some(Activity {
                min,
                max,
                lower_freedom,
                upper_freedom,
            })
        }

        pub(super) fn row_activity_with(
            &self,
            entries: &[(u32, i64)],
            override_col: (u32, ColState),
        ) -> Option<Activity> {
            let mut min = 0_i128;
            let mut max = 0_i128;
            let mut lower_freedom = SideFreedom::Bounded;
            let mut upper_freedom = SideFreedom::Bounded;
            for &(c_u32, a) in entries {
                let col = if c_u32 == override_col.0 {
                    &override_col.1
                } else {
                    self.cols.get(c_u32 as usize)?
                };
                if a > 0 {
                    lower_freedom = lower_freedom.join(col.steering.lower);
                    upper_freedom = upper_freedom.join(col.steering.upper);
                    min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                    max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                } else if a < 0 {
                    lower_freedom = lower_freedom.join(col.steering.upper);
                    upper_freedom = upper_freedom.join(col.steering.lower);
                    min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                    max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                }
            }
            Some(Activity {
                min,
                max,
                lower_freedom,
                upper_freedom,
            })
        }

        pub(super) fn into_presolved(
            self,
            orig_model: &model::Model,
        ) -> Option<presolve::Presolved> {
            let orig_columns = orig_model.columns();
            let orig_rows = orig_model.rows();
            let mut built = builder::Builder::new();
            let mut col_map = vec![None; self.cols.len()];
            let mut col_ids: Vec<Option<column::Id>> = vec![None; self.cols.len()];

            let mut reduced_columns = Vec::new();
            for (c_idx, col) in self.cols.iter().enumerate() {
                if !col.status.is_alive() {
                    continue;
                }
                let bounds = column::Bounds::new(col.lower, col.upper).ok()?;
                let id = if col.steering.any() {
                    built.steered(bounds, col.steering).ok()?
                } else {
                    built.column(bounds).ok()?
                };
                let cost = i64::try_from(col.cost).ok()?;
                let checked_cost = match cost {
                    0 => None,
                    nz => Some(term::Coefficient::try_from(nz).ok()?),
                };
                *col_map.get_mut(c_idx)? = Some(id);
                *col_ids.get_mut(c_idx)? = Some(id);
                reduced_columns.push(presolve::ReducedColumn {
                    id,
                    bounds,
                    steering: col.steering,
                    cost: checked_cost,
                });
            }

            let mut row_map = vec![None; self.rows.len()];
            let mut reduced_rows = Vec::new();
            for (r_idx, row_state) in self.rows.iter().enumerate() {
                if !row_state.status.is_alive() {
                    continue;
                }
                let mut pairs = Vec::with_capacity(row_state.entries.len());
                let mut red_terms = Vec::with_capacity(row_state.entries.len());
                for &(c_u32, coeff) in &row_state.entries {
                    if let Some(id) = col_ids.get(c_u32 as usize).copied().flatten() {
                        let checked_coeff = term::Coefficient::try_from(coeff).ok()?;
                        pairs.push((id, coeff));
                        red_terms.push((id, checked_coeff));
                    }
                }
                red_terms.sort_unstable_by_key(|&(id, _)| id);
                let terms = term::Terms::from_values(pairs).ok()?;
                let range = match (row_state.lower, row_state.upper) {
                    (None, None) => continue,
                    (None, Some(upper)) => row::Range::AtMost(upper),
                    (Some(lower), None) => row::Range::AtLeast(lower),
                    (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(lower),
                    (Some(lower), Some(upper)) => row::Range::between(lower, upper).ok()?,
                };
                let row_id = built.row(terms, range).ok()?;
                *row_map.get_mut(r_idx)? = Some(row_id);
                reduced_rows.push(presolve::ReducedRow {
                    id: row_id,
                    terms: red_terms,
                    range,
                });
            }

            let num_objs = self.num_objectives();
            let build_obj_terms = |obj_idx: usize| -> Option<term::Terms> {
                let mut pairs = Vec::new();
                for (c_idx, col) in self.cols.iter().enumerate() {
                    if !col.status.is_alive() {
                        continue;
                    }
                    let raw = self.col_cost(obj_idx, c_idx);
                    if raw == 0 {
                        continue;
                    }
                    let id = col_ids.get(c_idx).copied().flatten()?;
                    let cost = i64::try_from(raw).ok()?;
                    pairs.push((id, cost));
                }
                term::Terms::from_values(pairs).ok()
            };

            let mut all_terms = Vec::with_capacity(num_objs);
            for obj_idx in 0..num_objs {
                all_terms.push(build_obj_terms(obj_idx)?);
            }
            let built = built.objectives(all_terms).ok()?.0;

            let mut objective_gcds = Vec::with_capacity(num_objs);
            objective_gcds.push(self.obj_gcd);
            objective_gcds.extend(self.extra_gcds);
            let mut objective_offsets = Vec::with_capacity(num_objs);
            objective_offsets.push(self.obj_offset);
            objective_offsets.extend(self.extra_offsets);

            Some(presolve::Presolved {
                model: built.build(),
                stack: presolve::PostsolveStack {
                    orig_columns,
                    orig_rows,
                    col_map,
                    row_map,
                    objective_gcd: self.obj_gcd,
                    objective_offset: self.obj_offset,
                    objective_gcds,
                    objective_offsets,
                    steps: self.steps,
                },
                stats: self.stats,
                reduced_columns,
                reduced_rows,
            })
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct Activity {
        pub(super) min: i128,
        pub(super) max: i128,
        pub(super) lower_freedom: SideFreedom,
        pub(super) upper_freedom: SideFreedom,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum SingletonOutcome {
        Eliminated,
        Kept,
        Infeasible,
    }

    pub(super) fn div_exact_u64(val: value::Value, divisor: u64) -> Option<value::Value> {
        let abs_num = wide::Wide::from_limbs(val.magnitude());
        let num = match val.sign() {
            Ordering::Less => abs_num.checked_neg()?,
            Ordering::Equal => return Some(value::Value::ZERO),
            Ordering::Greater => abs_num,
        };
        let den =
            wide::Wide::from_limbs(val.denominator()).checked_mul_i128(i128::from(divisor))?;
        value::Value::fraction(num, u32::from(val.exponent()), den)
    }

    pub(super) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    pub(super) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }
}
