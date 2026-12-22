//! Arbitrary-precision primal feasibility verification and rational materialization.

use std::cmp::Ordering;

use num_traits::{Signed as _, Zero as _};

use milp_exact::{number, rational};

use super::acc;

enum NbAcc {
    Narrow(i128),
    Wide(acc::SplitAcc),
}

impl NbAcc {
    const fn new() -> Self {
        Self::Narrow(0)
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Narrow(acc) => *acc = 0,
            Self::Wide(acc) => acc.clear(),
        }
    }

    #[inline]
    fn add_prod(&mut self, coeff: i64, val: i64) {
        if coeff == 0 || val == 0 {
            return;
        }
        let prod = i128::from(coeff) * i128::from(val);
        match self {
            Self::Narrow(acc) => {
                if let Some(next) = acc.checked_add(prod) {
                    *acc = next;
                } else {
                    let mut wide = acc::SplitAcc::new();
                    wide.add_i128(*acc);
                    wide.add_i128(prod);
                    *self = Self::Wide(wide);
                }
            }
            Self::Wide(acc) => acc.add_i128(prod),
        }
    }

    #[inline]
    fn add_scaled_into(&self, target: &mut acc::SplitAcc, den: &num_bigint::BigInt) {
        match self {
            Self::Narrow(0) => {}
            Self::Narrow(acc) => target.add_mul_bigint_i128(den, *acc),
            Self::Wide(acc) => target.add_mul_split_bigint(acc, den),
        }
    }
}

pub(super) fn check_primals_big_obj(
    ctx: &crate::verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
) -> Option<num_bigint::BigInt> {
    let mut cmp_scratch = acc::CompareScratch::new();
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower.is_free() && nb_val < col.lower)
                || (!col.free_upper.is_free() && nb_val > col.upper)
            {
                return None;
            }
            continue;
        }
        let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
        if !col.free_lower.is_free()
            && cmp_scratch.cmp_big_vs_mul_i64(x_num, x_den, col.lower) == Ordering::Less
        {
            return None;
        }
        if !col.free_upper.is_free()
            && cmp_scratch.cmp_big_vs_mul_i64(x_num, x_den, col.upper) == Ordering::Greater
        {
            return None;
        }
    }

    let mut basic_acc = acc::SplitAcc::new();
    let mut nb_total = NbAcc::new();
    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        basic_acc.clear();
        nb_total.clear();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nb_total.add_prod(coeff, nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if !x_num.is_zero() {
                    basic_acc.add_mul_bigint_i64(x_num, coeff);
                }
            }
        }
        nb_total.add_scaled_into(&mut basic_acc, x_den);
        if !cmp_scratch.range_admits_split(range, &basic_acc, x_den) {
            return None;
        }
    }

    basic_acc.clear();
    nb_total.clear();
    for ((&c, &b_slot), &nb_val) in ctx
        .costs_min
        .iter()
        .zip(ctx.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                nb_total.add_prod(c, nb_val);
            }
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if !x_num.is_zero() {
                basic_acc.add_mul_bigint_i64(x_num, c);
            }
        }
    }
    nb_total.add_scaled_into(&mut basic_acc, x_den);
    Some(basic_acc.to_bigint())
}

pub(super) fn finish_primal_big(
    ctx: &crate::verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
    obj_num: num_bigint::BigInt,
) -> Option<crate::verify::PrimalCheck> {
    if ctx.need_duals == crate::verify::NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                if nb_val == 0 {
                    primal_nums.push(num_bigint::BigInt::zero());
                } else {
                    primal_nums.push(x_den * nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(x_num.clone());
            }
        }

        return Some(crate::verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: obj_num,
            common_den: x_den.clone(),
        });
    }

    let mut fixed_gcd = rational::FixedDenomGcd::new(x_den.magnitude());
    let x_den_neg = x_den.is_negative();
    let objective_min =
        number::Rational::from_bigint_parts_with_fixed_denom(obj_num, x_den_neg, &mut fixed_gcd)
            .ok()?;
    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(
                number::Rational::from_bigint_parts_with_fixed_denom(
                    x_num.clone(),
                    x_den_neg,
                    &mut fixed_gcd,
                )
                .ok()?,
            );
        }
    }

    Some(crate::verify::PrimalCheck::Exact {
        scaled_primals,
        objective_min,
    })
}

#[cfg(test)]
mod unit_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use milp_core::domain;
    use milp_exact::number;
    use milp_simplex::session::snapshot as simplex_snapshot;

    #[test]
    fn verify_primals_big_promotes_nonbasic_i128_accumulator_on_overflow() {
        let free_col = crate::verify::ActiveCol {
            lower: 0,
            upper: 0,
            free_lower: crate::verify::SideFreedom::Free,
            free_upper: crate::verify::SideFreedom::Free,
        };
        let bound_col = crate::verify::ActiveCol {
            lower: i64::MIN,
            upper: i64::MAX,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        };
        let cols = [free_col, bound_col, bound_col, bound_col];
        // Three nonbasic terms each contribute i64::MIN * i64::MIN = 2^126, overflowing i128 on
        // the second addition and verifying cancellation against the large basic term.
        let row_terms = [
            (0_usize, 1_i64),
            (1_usize, i64::MIN),
            (2_usize, i64::MIN),
            (3_usize, i64::MIN),
        ];
        let rows = [crate::verify::RowInfo {
            terms: &row_terms,
            range: Some(domain::Range::Equal(0)),
            box_lower: 0,
            box_upper: 0,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        }];
        let costs_min = [0_i64, i64::MIN, i64::MIN, i64::MIN];
        let col_statuses = [
            simplex_snapshot::Status::Basic,
            simplex_snapshot::Status::Lower,
            simplex_snapshot::Status::Lower,
            simplex_snapshot::Status::Lower,
        ];
        let row_statuses = [simplex_snapshot::Status::Lower];
        let col_to_basic = [0_u32, u32::MAX, u32::MAX, u32::MAX];
        let nonbasic_vals = [0_i64, i64::MIN, i64::MIN, i64::MIN];
        let ctx = crate::verify::EvalContext {
            cols: &cols,
            rows: &rows,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &[],
            need_duals: crate::verify::NeedDuals::Yes,
        };

        let x_den = num_bigint::BigInt::from(1_i128);
        let one_term = num_bigint::BigInt::from(i64::MIN) * num_bigint::BigInt::from(i64::MIN);
        let nb_sum = &one_term * 3_i64;
        let x_b_nums = [-&nb_sum];
        let obj_num = super::check_primals_big_obj(&ctx, &nonbasic_vals, &x_b_nums, &x_den)
            .expect("big primal obj check");
        let crate::verify::PrimalCheck::Exact {
            scaled_primals,
            objective_min,
        } = super::finish_primal_big(&ctx, &nonbasic_vals, &x_b_nums, &x_den, obj_num)
            .expect("big primal verification must promote i128 overflow cleanly")
        else {
            panic!("expected exact primal check");
        };
        assert_eq!(
            scaled_primals.first(),
            Some(&number::Rational::from_big(
                num_rational::BigRational::from_integer(-&nb_sum)
            ))
        );
        assert_eq!(
            objective_min,
            number::Rational::from_big(num_rational::BigRational::from_integer(nb_sum))
        );

        // Negative i128 overflow with x_den > 1: three nonbasic terms each contribute
        // i64::MIN * i64::MAX = -2^126 + 2^63, overflowing i128 negatively on the third addition.
        let neg_rows = [crate::verify::RowInfo {
            terms: &row_terms,
            range: Some(domain::Range::AtMost(0)),
            box_lower: 0,
            box_upper: 0,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        }];
        let neg_costs_min = [1_i64, i64::MIN, i64::MIN, i64::MIN];
        let neg_col_statuses = [
            simplex_snapshot::Status::Basic,
            simplex_snapshot::Status::Upper,
            simplex_snapshot::Status::Upper,
            simplex_snapshot::Status::Upper,
        ];
        let neg_nonbasic_vals = [0_i64, i64::MAX, i64::MAX, i64::MAX];
        let neg_ctx = crate::verify::EvalContext {
            cols: &cols,
            rows: &neg_rows,
            costs_min: &neg_costs_min,
            offset_min: 0,
            col_statuses: &neg_col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &[],
            need_duals: crate::verify::NeedDuals::Yes,
        };
        let neg_x_den = num_bigint::BigInt::from(6_i128);
        let neg_one_term = num_bigint::BigInt::from(i64::MIN) * num_bigint::BigInt::from(i64::MAX);
        let neg_nb_sum = &neg_one_term * 3_i64;
        let neg_x_b_nums = [-&neg_nb_sum * 6_i64 - 2_i64];
        let neg_obj_num =
            super::check_primals_big_obj(&neg_ctx, &neg_nonbasic_vals, &neg_x_b_nums, &neg_x_den)
                .expect("neg big primal obj check");
        let crate::verify::PrimalCheck::Exact {
            scaled_primals: neg_primals,
            objective_min: neg_obj,
        } = super::finish_primal_big(
            &neg_ctx,
            &neg_nonbasic_vals,
            &neg_x_b_nums,
            &neg_x_den,
            neg_obj_num,
        )
        .expect("big primal verification must promote negative i128 overflow with x_den > 1")
        else {
            panic!("expected exact primal check");
        };
        let expected_x0 = number::Rational::from_big(num_rational::BigRational::new(
            -&neg_nb_sum * 6_i64 - 2_i64,
            neg_x_den,
        ));
        assert_eq!(neg_primals.first(), Some(&expected_x0));
        assert_eq!(neg_obj, number::Rational::new(-1, 3).unwrap());
    }
}
