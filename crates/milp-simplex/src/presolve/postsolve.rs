//! Exact primal and basis postsolve reconstruction over ordered LP presolve reductions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::num::NonZeroU64;

use milp_exact::value;

use crate::model::{column, row, term};
use crate::presolve::working;

mod basis;

/// Ordered log of reductions used to reconstruct original-model primal values and bases.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveStack {
    pub(super) orig_columns: u32,
    pub(super) orig_rows: u32,
    pub(super) col_map: Vec<Option<column::Id>>,
    pub(super) row_map: Vec<Option<row::Id>>,
    pub(super) objective_gcd: i128,
    pub(super) objective_offset: i128,
    pub(super) objective_gcds: Vec<i128>,
    pub(super) objective_offsets: Vec<i128>,
    pub(super) steps: Vec<Reduction>,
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
            undo_step(step, &mut primals)?;
        }

        Ok(primals)
    }
}

/// Gives the columns `step` eliminated their values, from those of the columns it kept.
fn undo_step(step: &Reduction, primals: &mut [value::Value]) -> Result<(), PostsolveError> {
    match step {
        Reduction::FixedVar { col, value } | Reduction::ParallelFixed { col, value, .. } => {
            let value = value::Value::from_i128(i128::from(*value));
            write_slot(primals, col.get(), value)
        }
        Reduction::SubstitutedCol {
            col,
            coeff,
            rhs,
            terms,
            ..
        } => {
            let recovered = row_rest(*rhs, terms, primals)?
                .checked_mul_i128(i128::from(coeff.as_i64()))
                .ok_or(PostsolveError::ArithmeticOverflow)?;
            write_slot(primals, col.get(), recovered)
        }
        Reduction::SubstitutedScaledCol {
            col,
            coeff,
            rhs,
            terms,
            ..
        } => {
            let rest = row_rest(*rhs, terms, primals)?;
            let divided = working::div_exact_u64(rest, coeff.unsigned_abs());
            let recovered = if *coeff < 0 {
                divided.and_then(|divided| divided.checked_mul_i128(-1))
            } else {
                divided
            };
            let recovered = recovered.ok_or(PostsolveError::ArithmeticOverflow)?;
            write_slot(primals, col.get(), recovered)
        }
        Reduction::ParallelMerged {
            col,
            partner,
            partner_bounds,
            col_bounds,
        } => split_merged(
            (*col, *col_bounds),
            (*partner, *partner_bounds),
            None,
            primals,
        ),
        Reduction::ParallelScaledMerged {
            col,
            partner,
            partner_bounds,
            col_bounds,
            scale,
        } => split_merged(
            (*col, *col_bounds),
            (*partner, *partner_bounds),
            Some(*scale),
            primals,
        ),
        Reduction::ParallelRowMerged { .. } => Ok(()),
    }
}

/// `rhs − Σ terms` at `primals`.
fn row_rest(
    rhs: i64,
    terms: &[(column::Id, term::Coefficient)],
    primals: &[value::Value],
) -> Result<value::Value, PostsolveError> {
    let mut rest = value::Value::from_i128(i128::from(rhs));
    for &(other, a) in terms {
        rest = read_slot(primals, other.get())?
            .checked_mul_i128(i128::from(a.get()))
            .and_then(|term| rest.checked_sub(term))
            .ok_or(PostsolveError::ArithmeticOverflow)?;
    }
    Ok(rest)
}

/// Splits the value `partner` holds for both columns, `x_partner + scale · x_col`, giving the
/// partner the most its bound allows beside the column at its lower one.
fn split_merged(
    (col, col_bounds): (column::Id, column::Bounds),
    (partner, partner_bounds): (column::Id, column::Bounds),
    scale: Option<NonZeroU64>,
    primals: &mut [value::Value],
) -> Result<(), PostsolveError> {
    let overflow = PostsolveError::ArithmeticOverflow;
    let sum = read_slot(primals, partner.get())?;
    let mut col_lo = value::Value::from_i128(i128::from(col_bounds.lower()));
    if let Some(scale) = scale {
        col_lo = col_lo
            .checked_mul_i128(i128::from(scale.get()))
            .ok_or(overflow)?;
    }
    let part_hi = value::Value::from_i128(i128::from(partner_bounds.upper()));
    let cand = sum.checked_sub(col_lo).ok_or(overflow)?;
    let x_partner = match cand.compare(&part_hi).ok_or(overflow)? {
        Ordering::Less | Ordering::Equal => cand,
        Ordering::Greater => part_hi,
    };
    let rest = sum.checked_sub(x_partner).ok_or(overflow)?;
    let x_col = match scale {
        Some(scale) => working::div_exact_u64(rest, scale.get()).ok_or(overflow)?,
        None => rest,
    };
    write_slot(primals, partner.get(), x_partner)?;
    write_slot(primals, col.get(), x_col)
}

fn read_slot<T: Copy>(values: &[T], slot: u32) -> Result<T, PostsolveError> {
    usize::try_from(slot)
        .ok()
        .and_then(|slot| values.get(slot).copied())
        .ok_or(PostsolveError::InvalidIndex)
}

fn write_slot<T>(values: &mut [T], slot: u32, value: T) -> Result<(), PostsolveError> {
    let dst = usize::try_from(slot)
        .ok()
        .and_then(|slot| values.get_mut(slot));
    *dst.ok_or(PostsolveError::InvalidIndex)? = value;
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
