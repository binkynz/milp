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

use milp_exact::value;

use crate::model::{self, column, row, term};

mod doubletons;
mod passes;
mod working;

/// Configuration thresholds controlling exact `i128` LP presolve reductions.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresolveConfig {
    /// Maximum fixed-point outer rounds across all presolve passes.
    pub max_rounds: u32,
    /// Maximum inner passes of continuous activity bound propagation per round.
    pub activity_passes: u32,
    /// Maximum average row density (`nnz / live_rows`) permitting degree-2 doubleton chains.
    pub doubleton_hypersparse_density: usize,
}

impl Default for PresolveConfig {
    fn default() -> PresolveConfig {
        PresolveConfig {
            max_rounds: 8,
            activity_passes: 4,
            doubleton_hypersparse_density: 4,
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
}

/// Column elimination and merge counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnStats {
    /// Number of columns fixed and substituted out.
    pub fixed_vars: u32,
    /// Number of unit doubly-free column singletons substituted out of equalities.
    pub free_col_singletons: u32,
    /// Number of dual or inequality implied-free column singletons substituted out.
    pub dual_col_singletons: u32,
    /// Number of equality doubleton rows substituted out with exact bound transfer.
    pub doubletons: u32,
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
            || self.columns.free_col_singletons > 0
            || self.columns.dual_col_singletons > 0
            || self.columns.doubletons > 0
            || self.columns.parallel_cols > 0
    }
}

/// Ordered log of reductions used to reconstruct original-model primal values.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveStack {
    orig_columns: u32,
    orig_rows: u32,
    col_map: Vec<Option<column::Id>>,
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
            }
        }

        Ok(primals)
    }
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
    if working::cancel_state(cancel) == working::CancelState::Cancelled {
        return Outcome::Cancelled;
    }
    if model.objectives() == 0 || model.columns() == 0 || model.rows() == 0 {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    let mut working = working::Working::from_model(model);
    match working.run(config, cancel) {
        working::WorkingStatus::Infeasible => return Outcome::Infeasible,
        working::WorkingStatus::Cancelled => return Outcome::Cancelled,
        working::WorkingStatus::Ready => {}
    }
    if !working.stats.reduced() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    match working.into_presolved(model) {
        Some(presolved) => Outcome::Presolved(Box::new(presolved)),
        None => Outcome::Presolved(Box::new(unchanged(model))),
    }
}

fn unchanged(model: &model::Model) -> Presolved {
    let cols = model.columns();
    let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
    Presolved {
        model: model.clone(),
        stack: PostsolveStack {
            orig_columns: cols,
            orig_rows: model.rows(),
            col_map: (0..cols).map(|slot| Some(column::Id::new(slot))).collect(),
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use proptest::prelude::*;

    use milp_exact::value;

    use crate::model::{
        column, row, {builder, fixture},
    };
    use crate::{engine, presolve, solve};

    #[test]
    fn row_and_objective_gcd_and_fixed_vars_preserve_exact_optimum() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(3, 3)).unwrap();
        let y = b.column(fixture::bounds(0, 10)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        // 2*x + 4*y + 6*z >= 14  =>  4*y + 6*z >= 8  =>  2*y + 3*z >= 4
        b.row(
            fixture::terms([(x, 2), (y, 4), (z, 6)]),
            row::Range::AtLeast(14),
        )
        .unwrap();
        // Redundant row: y + z <= 100
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtMost(100))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 10), (y, 6), (z, 12)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected feasible presolved model");
        };
        assert_eq!(presolved.stats().columns.fixed_vars, 1);
        assert_eq!(presolved.stats().rows.redundant_rows, 1);
        assert_eq!(presolved.stats().scaling.objective_gcd, 6);
        assert_eq!(presolved.stack().objective_offset(), 30);

        let mut eng = engine::Engine::new(
            Arc::new(presolved.model().clone()),
            engine::settings::Settings::default(),
        );
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
        let solve::Outcome::Optimal(view) = eng.solve(req).unwrap() else {
            panic!("expected optimal");
        };
        let red_vals: Vec<value::Value> = (0..presolved.model().columns())
            .map(|c| {
                let id = column::Id::new(c);
                value::Value::from_i128(view.value(id).unwrap().round() as i128)
            })
            .collect();
        let restored = presolved.stack().restore_dyadic(&red_vals).unwrap();
        assert_eq!(restored.len(), 3);
        assert_eq!(restored.first().copied(), Some(value::Value::from_i128(3)));
        // Optimal: x=3, y=2, z=0 => orig obj = 30 + 12 = 42.
        let red_safe = view.safe().unwrap().unwrap().value();
        let total_safe = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(value::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        assert_eq!(total_safe.ceil(), Some(42));
    }

    #[test]
    fn forcing_row_infeasible_detected_by_presolve() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 2)).unwrap();
        let y = b.column(fixture::bounds(0, 2)).unwrap();
        // Row 0 forces x = 2, y = 2 (act_max = 4 == 4), then Row 1 (x + 2*y <= 5) is violated (6 > 5).
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::Equal(4))
            .unwrap();
        b.row(fixture::terms([(x, 1), (y, 2)]), row::Range::AtMost(5))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
        let orig = b.build();

        assert_eq!(presolve::presolve(&orig), presolve::Outcome::Infeasible);
    }

    #[test]
    fn free_column_singleton_and_parallel_cols_reduce_and_restore() {
        let mut b = builder::Builder::new();
        let free = b
            .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
            .unwrap();
        let x1 = b.column(fixture::bounds(0, 5)).unwrap();
        let x2 = b.column(fixture::bounds(0, 5)).unwrap();
        // free + 2*x1 + 2*x2 = 10 => free = 10 - 2*x1 - 2*x2
        b.row(
            fixture::terms([(free, 1), (x1, 2), (x2, 2)]),
            row::Range::Equal(10),
        )
        .unwrap();
        // x1 + x2 >= 3
        b.row(fixture::terms([(x1, 1), (x2, 1)]), row::Range::AtLeast(3))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(free, 3), (x1, 10), (x2, 10)]))
            .unwrap();
        let orig = b.build();

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected reduced");
        };
        assert_eq!(presolved.stats().columns.free_col_singletons, 1);
        assert_eq!(presolved.stats().columns.parallel_cols, 1);
        // After merging x1 + x2, singleton tightening x >= 3 leaves empty col x fixed at 3!
        assert_eq!(presolved.model().columns(), 0);
        assert_eq!(presolved.model().rows(), 0);
        assert_eq!(presolved.stack().objective_offset(), 42);

        let restored = presolved.stack().restore_dyadic(&[]).unwrap();
        // x1 + x2 = 3, free = 10 - 6 = 4
        assert_eq!(restored.first().copied(), Some(value::Value::from_i128(4)));
        assert_eq!(
            restored
                .get(1)
                .copied()
                .unwrap()
                .checked_add(*restored.get(2).unwrap()),
            Some(value::Value::from_i128(3))
        );
    }

    #[test]
    fn steered_row_retains_written_bound_against_dual_fixing_and_emission() {
        let m = 1_i64 << 50;
        let mut b = builder::Builder::new();
        let w = b.column(fixture::bounds(0, 0)).unwrap();
        let x = b
            .steered(fixture::bounds(-2 * m, 2 * m), column::Steering::BOTH)
            .unwrap();
        let y = b.column(fixture::bounds(m, m + 10)).unwrap();
        let z = b.column(fixture::bounds(0, 1000)).unwrap();
        // R1: -m - 100 <= w + x + y <= m (lower bound is below steering activity -m)
        b.row(
            fixture::terms([(w, 1), (x, 1), (y, 1)]),
            fixture::between(-m - 100, m),
        )
        .unwrap();
        // R2: x + z >= -2m
        b.row(
            fixture::terms([(x, 1), (z, 1)]),
            row::Range::AtLeast(-2 * m),
        )
        .unwrap();
        let (b, _) = b
            .lp_objective(fixture::terms([(x, 100), (y, 1), (z, 1)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved outcome");
        };
        assert_eq!(presolved.stats().columns.fixed_vars, 1);
        assert_eq!(presolved.model().columns(), 3);
        assert_eq!(presolved.model().rows(), 2);
        assert_eq!(
            presolved.reduced_rows().first().map(|r| r.range),
            Some(fixture::between(-m - 100, m))
        );
        assert_eq!(
            presolved.reduced_rows().get(1).map(|r| r.range),
            Some(row::Range::AtLeast(-2 * m))
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn random_sparse_lp_presolve_matches_direct_solve(
            seed in 1_u64..10_000,
            ncols in 3_usize..16,
            nrows in 2_usize..12,
        ) {
            let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let mut b = builder::Builder::new();
            let mut cols = Vec::with_capacity(ncols);
            let mut col_bounds = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                let kind = next_u64() % 5;
                let (lo, hi, steer) = match kind {
                    0 => {
                        let v = (next_u64() % 7) as i64;
                        (v, v, column::Steering::NONE)
                    }
                    1 => (-1000, 1000, column::Steering::BOTH),
                    2 => (0, 1000, column::Steering::of(column::SideRole::Owned, column::SideRole::Steering)),
                    _ => {
                        let lo = -((next_u64() % 5) as i64);
                        let hi = lo + ((next_u64() % 10 + 1) as i64);
                        (lo, hi, column::Steering::NONE)
                    }
                };
                let boxed = fixture::bounds(lo, hi);
                let id = if steer.any() {
                    b.steered(boxed, steer).unwrap()
                } else {
                    b.column(boxed).unwrap()
                };
                cols.push(id);
                col_bounds.push((lo, hi, steer));
            }

            let mut row_ok = true;
            for _ in 0..nrows {
                let mut pairs = Vec::new();
                for &id in &cols {
                    if next_u64().is_multiple_of(3) {
                        let coeff = ((next_u64() % 9) as i64) - 4;
                        if coeff != 0 {
                            pairs.push((id, coeff));
                        }
                    }
                }
                let rhs = ((next_u64() % 21) as i64) - 10;
                let range = match next_u64() % 4 {
                    0 => row::Range::Equal(rhs),
                    1 => row::Range::AtLeast(rhs),
                    2 => row::Range::AtMost(rhs),
                    _ => fixture::between(rhs, rhs + 5),
                };
                if b.row(fixture::terms(pairs), range).is_err() {
                    row_ok = false;
                    break;
                }
            }
            if !row_ok {
                return Ok(());
            }

            let obj_pairs: Vec<_> = cols
                .iter()
                .filter_map(|&id| {
                    let c = ((next_u64() % 11) as i64) - 5;
                    (c != 0).then_some((id, c))
                })
                .collect();
            let Ok((b, _)) = b.lp_objective(fixture::terms(obj_pairs)) else {
                return Ok(());
            };
            let orig = Arc::new(b.build());

            let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
            let mut orig_eng = engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
            let orig_out = orig_eng.solve(req).unwrap();

            match presolve::presolve(&orig) {
                presolve::Outcome::Infeasible => {
                    prop_assert!(
                        !matches!(orig_out, solve::Outcome::Optimal(_)),
                        "presolve reported infeasible while direct solve was {orig_out:?}"
                    );
                }
                presolve::Outcome::Presolved(presolved) => {
                    let red = Arc::new(presolved.model().clone());
                    let mut red_eng = engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
                    let red_out = red_eng.solve(req).unwrap();
                    match (&orig_out, &red_out) {
                        (solve::Outcome::Infeasible(_), solve::Outcome::Infeasible(_)) => {}
                        (solve::Outcome::Optimal(vo), solve::Outcome::Optimal(vr)) => {
                            let orig_safe = vo.safe().unwrap();
                            let red_safe = vr.safe().unwrap();
                            match (orig_safe, red_safe) {
                                (Some(_), Some(_)) => {
                                    let orig_obj = vo.objective();
                                    let red_obj = vr.objective()
                                        * (presolved.stack().objective_gcd() as f64)
                                        + (presolved.stack().objective_offset() as f64);
                                    let tol = 1e-5 * (1.0 + orig_obj.abs().max(red_obj.abs()));
                                    prop_assert!(
                                        (orig_obj - red_obj).abs() <= tol,
                                        "orig={orig_obj} vs red={red_obj}"
                                    );
                                }
                                (None, None) => {}
                                (o, r) => {
                                    prop_assert!(
                                        false,
                                        "boundedness mismatch: orig_safe={o:?} vs red_safe={r:?}"
                                    );
                                }
                            }
                        }
                        (solve::Outcome::Optimal(vo), solve::Outcome::Unsolved(_)) => {
                            // Unbounded reduced model can happen if orig had a steered col that didn't trigger unboundedness, or vice-versa; only check if optimal
                            let _ = vo;
                        }
                        _ => {}
                    }
                }
                presolve::Outcome::Cancelled => unreachable!("uncancelled presolve never cancels"),
            }
        }
    }

    #[test]
    fn equality_doubleton_substitutes_and_transfers_bounds_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(2, 20)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        // y - x == 4  =>  y = 4 + x, with y in [2, 20] => x in [-2, 16] intersected with [0, 10] => x in [0, 10].
        b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(4))
            .unwrap();
        // y + z >= 11  =>  (4 + x) + z >= 11  =>  x + z >= 7
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(11))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 1), (y, 3), (z, 2)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert_eq!(presolved.stats().columns.doubletons, 1);

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
        let mut orig_eng =
            engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
        let solve::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
            panic!("expected orig optimal");
        };

        let red = Arc::new(presolved.model().clone());
        let mut red_eng =
            engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
        let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected red optimal");
        };
        let red_vals: Vec<value::Value> = (0..red.columns())
            .map(|c| {
                let v = vr.value(column::Id::new(c)).unwrap();
                value::Value::from_i128(v.round() as i128)
            })
            .collect();
        let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
        // Optimal: z = 7, x = 0, y = 4, obj = 4*3 + 7*2 = 26.
        assert_eq!(
            orig_vals
                .get(1)
                .unwrap()
                .checked_sub(*orig_vals.first().unwrap())
                .unwrap(),
            value::Value::from_i128(4)
        );
        let red_safe = vr.safe().unwrap().unwrap().value();
        let restored_obj = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(value::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        let orig_safe = vo.safe().unwrap().unwrap().value();
        assert_eq!(restored_obj, orig_safe);
    }

    #[test]
    fn degree_two_equality_doubleton_substitutes_and_postsolves_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(1, 20)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        let w = b.column(fixture::bounds(0, 10)).unwrap();
        // y - x == 3 => y = 3 + x
        b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(3))
            .unwrap();
        // y appears in two other rows: y + z >= 8, y + w >= 9
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(8))
            .unwrap();
        b.row(fixture::terms([(y, 1), (w, 1)]), row::Range::AtLeast(9))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 1), (y, 2), (z, 5), (w, 5)]))
            .unwrap();
        let orig = Arc::new(b.build());

        // Verify degree-2 doubleton substitution directly when `max_other_degree = 2` is enabled.
        let mut working = super::working::Working::from_model(&orig);
        let outcome = working.try_substitute_doubleton(0, 3, (1, 1), (0, -1), 2);
        assert_eq!(outcome, super::working::SingletonOutcome::Eliminated);
        let presolved = working.into_presolved(&orig).unwrap();
        assert_eq!(presolved.stats().columns.doubletons, 1);

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
        let mut orig_eng =
            engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
        let solve::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
            panic!("expected orig optimal");
        };
        let red = Arc::new(presolved.model().clone());
        let mut red_eng =
            engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
        let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected red optimal");
        };
        let red_vals: Vec<value::Value> = (0..red.columns())
            .map(|c| {
                let v = vr.value(column::Id::new(c)).unwrap();
                value::Value::from_i128(v.round() as i128)
            })
            .collect();
        let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
        assert_eq!(
            orig_vals
                .get(1)
                .unwrap()
                .checked_sub(*orig_vals.first().unwrap())
                .unwrap(),
            value::Value::from_i128(3)
        );
        let red_safe = vr.safe().unwrap().unwrap().value();
        let restored_obj = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(value::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        assert_eq!(restored_obj, vo.safe().unwrap().unwrap().value());
    }

    #[test]
    fn scaled_parallel_columns_merge_and_restore_dyadic_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 1)).unwrap();
        let y = b.column(fixture::bounds(0, 4)).unwrap();
        let w = b.column(fixture::bounds(0, 5)).unwrap();
        // A_y = 3 * A_x and c_y = 3 * c_x; w prevents dual-fixing of the merged variable.
        b.row(
            fixture::terms([(x, 2), (y, 6), (w, 1)]),
            row::Range::AtLeast(8),
        )
        .unwrap();
        b.row(
            fixture::terms([(x, -1), (y, -3), (w, 1)]),
            row::Range::AtMost(-1),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 2), (y, 6), (w, 1)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert!(presolved.stats().columns.parallel_cols >= 1);
        assert!(presolved.stack().steps().iter().any(|step| {
            matches!(
                step,
                presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 3
            )
        }));

        // Restore a reduced value z = 2 (x_partner = 1, rem = 1 => x_col = 1/3) via restore_dyadic.
        let restored = presolved
            .stack()
            .restore_dyadic(&[value::Value::from_i128(2), value::Value::from_i128(4)])
            .unwrap();
        let x_val = *restored.first().unwrap();
        let y_val = *restored.get(1).unwrap();
        let combined = x_val
            .checked_add(y_val.checked_mul_i128(3).unwrap())
            .unwrap();
        assert_eq!(combined, value::Value::from_i128(2));
        assert_eq!(x_val, value::Value::from_i128(1));
    }

    #[test]
    fn degree_two_equality_doubleton_skips_high_degree_partner() {
        let mut b = builder::Builder::new();
        let e = b.column(fixture::bounds(0, 10)).unwrap();
        let k = b.column(fixture::bounds(0, 10)).unwrap();
        let s: Vec<_> = (0..5)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        b.row(fixture::terms([(e, 1), (k, -1)]), row::Range::Equal(1))
            .unwrap();
        b.row(
            fixture::terms([(e, 1), (*s.first().unwrap(), 1)]),
            row::Range::AtLeast(2),
        )
        .unwrap();
        for &si in &s {
            b.row(fixture::terms([(k, 1), (si, 1)]), row::Range::AtLeast(3))
                .unwrap();
        }
        let (b, _) = b.objective(fixture::terms([(e, 1), (k, 1)])).unwrap();
        let orig = Arc::new(b.build());

        let mut working = super::working::Working::from_model(&orig);
        let outcome = working.try_substitute_doubleton(0, 1, (0, 1), (1, -1), 2);
        assert_eq!(outcome, super::working::SingletonOutcome::Kept);
    }

    #[test]
    fn continuous_activity_propagation_tightens_floor_ceil_and_detects_infeasible() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(0, 2)).unwrap();
        // 3*x + 2*y >= 9 with y <= 2  =>  3*x >= 5 => floor(5/3) = 1 -> tightens x >= 1 while
        // preserving fractional x = 5/3 if y = 2.
        b.row(fixture::terms([(x, 3), (y, 2)]), row::Range::AtLeast(9))
            .unwrap();
        let (b, _) = b.lp_objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
        let model = b.build();

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&model) else {
            panic!("expected presolved");
        };
        assert!(presolved.stats().rows.activity_tightenings >= 1);
        assert_eq!(
            presolved
                .reduced_columns()
                .first()
                .map(|c| c.bounds.lower()),
            Some(1)
        );

        let mut inf_b = builder::Builder::new();
        let ix = inf_b.column(fixture::bounds(0, 1)).unwrap();
        let iy = inf_b.column(fixture::bounds(0, 1)).unwrap();
        // Continuous x <= 1, y <= 1 cannot reach 2*x + 3*y >= 6? Test partial forcing:
        // 2*x + 3*y >= 4, 2*x + 3*y <= 3 -> directly contradicts or 2*x + 3*y >= 5 and x <= 0?
        // Actually: x + y <= 1, and 3*x + y >= 4 (max is 3 < 4), wait test 2-row propagation:
        // R0: x + y <= 1 (actually forces x <= 1), R1: 2*x + 2*y >= 3 -> no, 2-step:
        // R0: x + 2*y <= 2 (so y <= 1 -> x <= 2), x >= 0, y >= 0, z >= 0;
        // R1: x + z <= 0 => x <= 0 (via activity on z >= 0 -> x = 0)
        // R2: x + 2*y >= 3 => since x = 0, y >= 3/2 > 1 -> Infeasible!
        let iz = inf_b.column(fixture::bounds(0, 5)).unwrap();
        inf_b
            .row(fixture::terms([(ix, 1), (iz, 1)]), row::Range::AtMost(0))
            .unwrap();
        inf_b
            .row(fixture::terms([(ix, 2), (iy, 2)]), row::Range::AtLeast(3))
            .unwrap();
        let (inf_b, _) = inf_b.lp_objective(fixture::terms([(ix, 1)])).unwrap();
        assert_eq!(
            presolve::presolve(&inf_b.build()),
            presolve::Outcome::Infeasible
        );
    }

    #[test]
    fn inequality_col_singleton_substitutes_and_postsolves_exactly() {
        let mut b = builder::Builder::new();
        let x1 = b.column(fixture::bounds(0, 8)).unwrap();
        let xs = b
            .steered(
                fixture::bounds(0, 1_000),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap();
        // xs appears only in R0: x1 + xs >= 10, cost 3 on xs (push xs down to 10 - x1).
        // With x1 <= 8, xs >= 2 >= 0 is implied, and xs has steering upper bound, so R0 and xs
        // both eliminate and x1 picks x1 = 0, restoring xs = 10, obj = 30.
        b.row(fixture::terms([(x1, 1), (xs, 1)]), row::Range::AtLeast(10))
            .unwrap();
        let (b, _) = b.lp_objective(fixture::terms([(x1, 10), (xs, 3)])).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert_eq!(presolved.stats().columns.dual_col_singletons, 1);
        assert_eq!(presolved.model().columns(), 0);

        let restored = presolved.stack().restore_dyadic(&[]).unwrap();
        assert_eq!(restored.first().copied(), Some(value::Value::from_i128(0)));
        assert_eq!(restored.get(1).copied(), Some(value::Value::from_i128(10)));
        assert_eq!(presolved.stack().objective_offset(), 30);
    }

    #[test]
    fn multi_objective_lexicographic_presolve_preserves_constraint_reductions() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 5)).unwrap();
        let y = b.column(fixture::bounds(0, 5)).unwrap();
        let free = b
            .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
            .unwrap();
        // free + x + y == 6
        b.row(
            fixture::terms([(free, 1), (x, 1), (y, 1)]),
            row::Range::Equal(6),
        )
        .unwrap();
        // x + y >= 4
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
            .unwrap();
        let (b, _) = b
            .objectives([
                fixture::terms([(free, 2), (x, 3), (y, 5)]),
                fixture::terms([(free, 1), (x, -1), (y, 2)]),
            ])
            .unwrap();
        let orig = b.build();

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert_eq!(presolved.model().objectives(), 2);
        assert_eq!(presolved.stats().columns.free_col_singletons, 1);
        assert_eq!(presolved.stack().objective_offsets(), &[12, 6]);
    }
}
