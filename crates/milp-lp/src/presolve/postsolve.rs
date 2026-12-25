//! Backward replay of presolve reductions over exact numerators or a floating-point iterate.

use std::num::NonZeroU64;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_exact::{integer, number, rational};
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{model as simplex_model, presolve as simplex_presolve, solve as simplex_solve};

use crate::verify;

/// Column recovery recorded by one [`simplex_presolve::Reduction`], with unit coefficients folded
/// into the scaled form.
enum Step<'a> {
    Fixed {
        col: usize,
        value: i64,
    },
    /// `coeff * col + terms = rhs`.
    Substituted {
        col: usize,
        coeff: i64,
        rhs: i64,
        terms: &'a [(simplex_model::column::Id, simplex_model::term::Coefficient)],
    },
    Split(Split),
    /// Row-only reduction that recovers no column.
    Row,
}

/// Merged column `partner + scale * col` to split back within both boxes.
#[derive(Clone, Copy)]
struct Split {
    col: usize,
    partner: usize,
    scale: NonZeroU64,
    col_bounds: simplex_model::column::Bounds,
    partner_bounds: simplex_model::column::Bounds,
}

fn slot(col: simplex_model::column::Id) -> usize {
    col.get() as usize
}

/// Decodes `reduction`, or `None` for a kind this replay does not know.
fn decode(reduction: &simplex_presolve::Reduction) -> Option<Step<'_>> {
    Some(match reduction {
        simplex_presolve::Reduction::FixedVar { col, value }
        | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => Step::Fixed {
            col: slot(*col),
            value: *value,
        },
        simplex_presolve::Reduction::SubstitutedCol {
            col,
            coeff,
            rhs,
            terms,
            ..
        } => Step::Substituted {
            col: slot(*col),
            coeff: coeff.as_i64(),
            rhs: *rhs,
            terms,
        },
        simplex_presolve::Reduction::SubstitutedScaledCol {
            col,
            coeff,
            rhs,
            terms,
            ..
        } => Step::Substituted {
            col: slot(*col),
            coeff: *coeff,
            rhs: *rhs,
            terms,
        },
        simplex_presolve::Reduction::ParallelMerged {
            col,
            partner,
            partner_bounds,
            col_bounds,
        } => Step::Split(Split {
            col: slot(*col),
            partner: slot(*partner),
            scale: NonZeroU64::MIN,
            col_bounds: *col_bounds,
            partner_bounds: *partner_bounds,
        }),
        simplex_presolve::Reduction::ParallelScaledMerged {
            col,
            partner,
            partner_bounds,
            col_bounds,
            scale,
        } => Step::Split(Split {
            col: slot(*col),
            partner: slot(*partner),
            scale: *scale,
            col_bounds: *col_bounds,
            partner_bounds: *partner_bounds,
        }),
        simplex_presolve::Reduction::ParallelRowMerged { .. } => Step::Row,
        _ => return None,
    })
}

/// Uncrushes reduced-model primals through `stack` in reverse order using caller-supplied
/// value and status lookups (steering-only; never touches exact certificates).
fn uncrush_primals(
    stack: &simplex_presolve::PostsolveStack,
    default_status: simplex_snapshot::Status,
    value_of: impl Fn(simplex_model::column::Id) -> Option<f64>,
    status_of: impl Fn(simplex_model::column::Id) -> Option<simplex_snapshot::Status>,
) -> Option<Vec<f64>> {
    let (mut primals, mut statuses): (Vec<f64>, Vec<simplex_snapshot::Status>) = stack
        .col_map()
        .iter()
        .map(|mapped| {
            (
                mapped.and_then(&value_of).unwrap_or(0.0),
                mapped.and_then(&status_of).unwrap_or(default_status),
            )
        })
        .unzip();

    for reduction in stack.steps().iter().rev() {
        match decode(reduction)? {
            Step::Fixed { col, value } => *primals.get_mut(col)? = value as f64,
            Step::Substituted {
                col,
                coeff,
                rhs,
                terms,
            } => {
                if coeff == 0 {
                    return None;
                }
                let mut acc = rhs as f64;
                for &(other, a) in terms {
                    acc -= primals.get(slot(other))? * (a.get() as f64);
                }
                *primals.get_mut(col)? = acc / (coeff as f64);
                *statuses.get_mut(col)? = simplex_snapshot::Status::Basic;
            }
            Step::Split(split) => split_steering(split, &mut primals, &mut statuses)?,
            Step::Row => {}
        }
    }

    Some(primals)
}

/// Original-order steering primals recovered from a reduced-model iterate.
pub(super) fn uncrush_iterate(
    stack: &simplex_presolve::PostsolveStack,
    iterate: &simplex_solve::solution::Iterate<'_>,
) -> Option<Vec<f64>> {
    uncrush_primals(
        stack,
        simplex_snapshot::Status::Lower,
        |col| iterate.value(col),
        |col| iterate.status(col),
    )
}

/// Original-order steering primals recovered from a reduced-model interior iterate.
///
/// Seeds mapped and unmapped columns as [`simplex_snapshot::Status::Basic`] so
/// [`split_steering`] takes its feasible interior branch even when a merged column is later
/// fixed. Returns `None` when `x` is empty, mismatched in length, or contains/produces any
/// non-finite value.
pub(super) fn uncrush_interior_primal(
    stack: &simplex_presolve::PostsolveStack,
    x: &[f64],
) -> Option<Vec<f64>> {
    let expected_red = stack.col_map().iter().flatten().count();
    if x.is_empty()
        || x.len() != expected_red
        || !x.iter().all(|v| v.is_finite())
        || stack
            .col_map()
            .iter()
            .flatten()
            .any(|&col| slot(col) >= x.len())
    {
        return None;
    }
    let primals = uncrush_primals(
        stack,
        simplex_snapshot::Status::Basic,
        |col| x.get(slot(col)).copied(),
        |_| Some(simplex_snapshot::Status::Basic),
    )?;
    primals.iter().all(|v| v.is_finite()).then_some(primals)
}

fn split_steering(
    split: Split,
    primals: &mut [f64],
    statuses: &mut [simplex_snapshot::Status],
) -> Option<()> {
    let (part_lo, part_hi) = (
        split.partner_bounds.lower() as f64,
        split.partner_bounds.upper() as f64,
    );
    let (col_lo, col_hi) = (
        split.col_bounds.lower() as f64,
        split.col_bounds.upper() as f64,
    );
    let scale = split.scale.get() as f64;
    let status = *statuses.get(split.partner)?;
    let (x_partner, x_col) = match status {
        simplex_snapshot::Status::Lower => {
            *statuses.get_mut(split.col)? = status;
            (part_lo, col_lo)
        }
        simplex_snapshot::Status::Upper => {
            *statuses.get_mut(split.col)? = status;
            (part_hi, col_hi)
        }
        simplex_snapshot::Status::Basic => {
            let sum = *primals.get(split.partner)?;
            let cand = sum - scale * col_lo;
            if cand <= part_hi + 1e-9 {
                *statuses.get_mut(split.col)? = simplex_snapshot::Status::Lower;
                (cand.max(part_lo), col_lo)
            } else {
                *statuses.get_mut(split.partner)? = simplex_snapshot::Status::Upper;
                *statuses.get_mut(split.col)? = simplex_snapshot::Status::Basic;
                (part_hi, (sum - part_hi) / scale)
            }
        }
    };
    *primals.get_mut(split.partner)? = x_partner;
    *primals.get_mut(split.col)? = x_col;
    Some(())
}

pub(super) fn abs_rem_u64(val: &num_bigint::BigInt, divisor: NonZeroU64) -> u64 {
    let divisor = divisor.get();
    if divisor == 1 {
        return 0;
    }
    let d = u128::from(divisor);
    let mut rem = 0_u128;
    for limb in val.magnitude().iter_u64_digits().rev() {
        rem = ((rem << 64) | u128::from(limb)) % d;
    }
    u64::try_from(rem).unwrap_or(0)
}

pub(super) fn reduce_quotient(
    num: num_bigint::BigInt,
    den: NonZeroU64,
) -> (num_bigint::BigInt, u64) {
    let den_u64 = den.get();
    let g = integer::gcd_u64(abs_rem_u64(&num, den), den_u64);
    let num_red = if g > 1 { num / g } else { num };
    (num_red, den_u64 / g)
}

/// Exact point `nums / den`, with the factor `growth` its denominator gained during replay.
struct ExactPoint {
    nums: Vec<num_bigint::BigInt>,
    den: num_bigint::BigInt,
    growth: num_bigint::BigInt,
}

impl ExactPoint {
    fn scaled(&self, value: i64) -> num_bigint::BigInt {
        if value == 0 {
            num_bigint::BigInt::zero()
        } else {
            num_bigint::BigInt::from(value) * &self.den
        }
    }

    /// Sets `col` to `num / (den * divisor)`, growing the shared denominator as needed.
    fn set_quotient(
        &mut self,
        col: usize,
        num: num_bigint::BigInt,
        divisor: NonZeroU64,
    ) -> Option<()> {
        let (num, factor) = reduce_quotient(num, divisor);
        if factor > 1 {
            for other in &mut self.nums {
                if !other.is_zero() {
                    *other *= factor;
                }
            }
            self.den *= factor;
            self.growth *= factor;
        }
        *self.nums.get_mut(col)? = num;
        Some(())
    }

    fn undo(&mut self, reduction: &simplex_presolve::Reduction) -> Option<()> {
        match decode(reduction)? {
            Step::Fixed { col, value } => *self.nums.get_mut(col)? = self.scaled(value),
            Step::Substituted {
                col,
                coeff,
                rhs,
                terms,
            } => {
                let mut acc = self.scaled(rhs);
                for &(other, a) in terms {
                    let x_other = self.nums.get(slot(other))?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                if coeff < 0 {
                    acc = -acc;
                }
                self.set_quotient(col, acc, NonZeroU64::new(coeff.unsigned_abs())?)?;
            }
            Step::Split(split) => {
                let sum = self.nums.get(split.partner)?.clone();
                let col_lo = self.scaled(split.col_bounds.lower()) * split.scale.get();
                let part_hi = self.scaled(split.partner_bounds.upper());
                let x_partner = (&sum - col_lo).min(part_hi);
                let rest = sum - &x_partner;
                *self.nums.get_mut(split.partner)? = x_partner;
                self.set_quotient(split.col, rest, split.scale)?;
            }
            Step::Row => {}
        }
        Some(())
    }
}

/// Uncrushes reduced integer numerators through `stack` and verifies every original bound, row,
/// and objective identity in exact `i128`/`BigInt` arithmetic.
#[must_use]
pub(super) fn postsolve_and_verify(
    input: &super::PresolveInput<'_>,
    stack: &simplex_presolve::PostsolveStack,
    red_primal_nums: &[num_bigint::BigInt],
    red_obj_num: &num_bigint::BigInt,
    common_den: &num_bigint::BigInt,
) -> Option<(number::Rational, Vec<number::Rational>)> {
    let expected_red = stack.col_map().iter().flatten().count();
    if !common_den.is_positive() || red_primal_nums.len() != expected_red {
        return None;
    }

    let mut point = ExactPoint {
        nums: stack
            .col_map()
            .iter()
            .map(|mapped| match mapped {
                Some(col) => red_primal_nums.get(slot(*col)).cloned(),
                None => Some(num_bigint::BigInt::zero()),
            })
            .collect::<Option<_>>()?,
        den: common_den.clone(),
        growth: num_bigint::BigInt::one(),
    };
    for reduction in stack.steps().iter().rev() {
        point.undo(reduction)?;
    }
    let ExactPoint { nums, den, growth } = point;

    if !verify::primal::verify_orig_primals(input.prime_bounds, input.rows, &nums, &den) {
        return None;
    }

    let mut orig_obj_num = num_bigint::BigInt::zero();
    for &(c_idx, cost) in &input.objective.terms {
        let val = nums.get(c_idx)?;
        if cost != 0 && !val.is_zero() {
            orig_obj_num += val * cost;
        }
    }
    let expected = red_obj_num * growth * num_bigint::BigInt::from(stack.objective_gcd())
        + num_bigint::BigInt::from(stack.objective_offset()) * &den;
    if orig_obj_num != expected {
        return None;
    }

    let mut fixed_gcd = rational::FixedDenomGcd::new(den.magnitude());
    let mut to_rational =
        |num| number::Rational::from_bigint_parts_with_fixed_denom(num, false, &mut fixed_gcd).ok();
    let scaled_obj = to_rational(orig_obj_num)?;
    let scaled_primals = nums
        .into_iter()
        .map(to_rational)
        .collect::<Option<Vec<_>>>()?;

    Some((scaled_obj, scaled_primals))
}
