//! Deferred unreduced primal witnesses and fused exact unscaling with single GCD reduction.
//!
//! Defers every `FixedDenomGcd` reduction until both primal and dual checks succeed, and fuses
//! exact row/column/objective unscaling (`sign * row_scale / sigma`, `sign * col_scale / sigma`,
//! `1 / col_scale`, `sign / sigma`) directly into the single canonical reduction pass.

mod big;
mod single_dual;

use num_traits::Zero as _;

use milp_core::{invariant, scale as core_scale};
use milp_exact::{number, rational};

use super::dual;

/// Unreduced verified primal basis witness retaining raw numerators and positive denominator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DeferredPrimal {
    /// Inline `i128` fast-path witness.
    Small {
        /// Exact scaled nonbasic coordinate values indexed by column slot.
        nonbasic_vals: Vec<i64>,
        /// Basic slot index per column, or `u32::MAX` for nonbasic columns.
        col_to_basic: Vec<u32>,
        /// Basic variable numerators over positive `x_den`.
        x_b_nums: Vec<i128>,
        /// Minimization objective numerator over positive `x_den`.
        objective_min_num: i128,
        /// Strictly positive shared denominator.
        x_den: i128,
    },
    /// Arbitrary-precision witness.
    Big {
        /// Exact scaled nonbasic coordinate values indexed by column slot.
        nonbasic_vals: Vec<i64>,
        /// Basic slot index per column, or `u32::MAX` for nonbasic columns.
        col_to_basic: Vec<u32>,
        /// Basic variable numerators over positive `x_den`.
        x_b_nums: Vec<num_bigint::BigInt>,
        /// Minimization objective numerator over positive `x_den`.
        objective_min_num: num_bigint::BigInt,
        /// Strictly positive shared denominator.
        x_den: num_bigint::BigInt,
    },
}

impl DeferredPrimal {
    /// Expands the deferred witness into common-denominator integer numerators without running GCD.
    pub(crate) fn into_scaled(self) -> Result<super::PrimalCheck, crate::LpError> {
        match self {
            Self::Small {
                nonbasic_vals,
                col_to_basic,
                x_b_nums,
                objective_min_num,
                x_den,
            } => {
                let common_den = num_bigint::BigInt::from(x_den);
                let mut primal_nums = Vec::with_capacity(col_to_basic.len());
                for (b_slot, nb_val) in col_to_basic.into_iter().zip(nonbasic_vals) {
                    if b_slot == u32::MAX {
                        let num = match i128::from(nb_val).checked_mul(x_den) {
                            Some(v) => num_bigint::BigInt::from(v),
                            None => &common_den * nb_val,
                        };
                        primal_nums.push(num);
                    } else {
                        let v = x_b_nums
                            .get(b_slot as usize)
                            .copied()
                            .ok_or_else(|| invariant::Error::engine(&"unscale::basic_primal"))?;
                        primal_nums.push(num_bigint::BigInt::from(v));
                    }
                }
                Ok(super::PrimalCheck::Scaled {
                    primal_nums,
                    objective_min_num: num_bigint::BigInt::from(objective_min_num),
                    common_den,
                })
            }
            Self::Big {
                nonbasic_vals,
                col_to_basic,
                x_b_nums,
                objective_min_num,
                x_den,
            } => {
                let mut primal_nums = Vec::with_capacity(col_to_basic.len());
                for (b_slot, nb_val) in col_to_basic.into_iter().zip(nonbasic_vals) {
                    if b_slot == u32::MAX {
                        let num = if nb_val == 0 {
                            num_bigint::BigInt::zero()
                        } else {
                            &x_den * nb_val
                        };
                        primal_nums.push(num);
                    } else {
                        let num = x_b_nums
                            .get(b_slot as usize)
                            .cloned()
                            .ok_or_else(|| invariant::Error::engine(&"unscale::basic_primal"))?;
                        primal_nums.push(num);
                    }
                }
                Ok(super::PrimalCheck::Scaled {
                    primal_nums,
                    objective_min_num,
                    common_den: x_den,
                })
            }
        }
    }
}

/// Canonical unscaled optimal objective, primal, dual, and reduced-cost vectors.
pub(crate) struct UnscaledSolutionParts {
    /// Original-space exact objective value.
    pub objective: number::Rational,
    /// Original-space exact primal coordinates.
    pub primals: Vec<number::Rational>,
    /// Original-space exact dual multipliers (empty when `NeedDuals::ScaledOnly`).
    pub duals: Vec<number::Rational>,
    /// Original-space exact reduced costs (empty when `NeedDuals::ScaledOnly`).
    pub reduced_costs: Vec<number::Rational>,
}

/// Unscales verified unreduced primal and dual witnesses in a single fused reduction pass so
/// every coordinate is reduced to canonical lowest terms at most once.
pub(crate) fn unscale_and_reduce_basis(
    primal: DeferredPrimal,
    duals: dual::DeferredDuals,
    sense: crate::LpSense,
    rescale: &core_scale::ObjectiveRescale,
    rows: &[crate::MirrorRow],
    col_scales: &[number::Rational],
) -> Result<UnscaledSolutionParts, crate::LpError> {
    let sigma = rescale.sigma();
    if !sigma.is_positive() {
        return Err(crate::LpError::Overflow);
    }
    let sign = match sense {
        crate::LpSense::Minimize => number::Rational::one(),
        crate::LpSense::Maximize => number::Rational::from(-1_i128),
    };
    let inv_sigma = sign.checked_div(sigma).ok_or(crate::LpError::Overflow)?;
    let mut scratch = rational::GcdScratch::new();

    let (primals, objective, fixed_x) = unscale_primal_and_obj(
        primal,
        &inv_sigma,
        rescale.constant(),
        col_scales,
        &mut scratch,
    )?;

    let (unscaled_duals, unscaled_rcs) = unscale_duals_and_rcs(
        duals,
        &inv_sigma,
        sigma,
        rows,
        col_scales,
        fixed_x,
        &mut scratch,
    )?;

    Ok(UnscaledSolutionParts {
        objective,
        primals,
        duals: unscaled_duals,
        reduced_costs: unscaled_rcs,
    })
}

#[inline]
fn scale_ratio<'a>(
    scale: &'a number::Rational,
    inv_sigma: &'a number::Rational,
) -> std::borrow::Cow<'a, number::Rational> {
    if inv_sigma.as_i128() == Some(1) {
        std::borrow::Cow::Borrowed(scale)
    } else if scale.as_i128() == Some(1) {
        std::borrow::Cow::Borrowed(inv_sigma)
    } else if inv_sigma.as_i128() == Some(-1) {
        std::borrow::Cow::Owned(-scale)
    } else if scale.as_i128() == Some(-1) {
        std::borrow::Cow::Owned(-inv_sigma)
    } else {
        std::borrow::Cow::Owned(scale * inv_sigma)
    }
}

type PrimalUnscaleOut = (
    Vec<number::Rational>,
    number::Rational,
    Option<rational::FixedDenomGcd>,
);

fn unscale_primal_and_obj(
    primal: DeferredPrimal,
    obj_ratio: &number::Rational,
    constant: &number::Rational,
    col_scales: &[number::Rational],
    scratch: &mut rational::GcdScratch,
) -> Result<PrimalUnscaleOut, crate::LpError> {
    match primal {
        DeferredPrimal::Small {
            nonbasic_vals,
            col_to_basic,
            x_b_nums,
            objective_min_num,
            x_den,
        } => {
            if x_den <= 0 {
                return Err(invariant::Error::engine(&"unscale::primal_denominator").into());
            }
            let mut x_den_big: Option<num_bigint::BigInt> = None;
            let mut primals = Vec::with_capacity(col_to_basic.len());
            for ((&b_slot, &nb_val), cs) in col_to_basic.iter().zip(&nonbasic_vals).zip(col_scales)
            {
                if cs.is_zero() {
                    return Err(crate::LpError::Overflow);
                }
                if b_slot == u32::MAX {
                    let x = if nb_val == 0 {
                        number::Rational::zero()
                    } else if cs.as_i128() == Some(1) {
                        number::Rational::from(i128::from(nb_val))
                    } else {
                        number::Rational::from(i128::from(nb_val))
                            .checked_div(cs)
                            .ok_or(crate::LpError::Overflow)?
                    };
                    primals.push(x);
                } else {
                    let &x_num = x_b_nums
                        .get(b_slot as usize)
                        .ok_or_else(|| invariant::Error::engine(&"unscale::basic_primal"))?;
                    primals.push(reduce_i128_div_scale(
                        x_num,
                        x_den,
                        &mut x_den_big,
                        cs,
                        scratch,
                    )?);
                }
            }
            let oriented = reduce_i128_mul_ratio(
                objective_min_num,
                x_den,
                &mut x_den_big,
                obj_ratio,
                scratch,
            )?;
            Ok((primals, oriented + constant, None))
        }
        DeferredPrimal::Big {
            nonbasic_vals,
            col_to_basic,
            x_b_nums,
            objective_min_num,
            x_den,
        } => big::unscale_big_primal_and_obj(
            big::BigPrimalWitness {
                nonbasic_vals,
                col_to_basic,
                x_b_nums,
                objective_min_num,
                x_den,
            },
            obj_ratio,
            constant,
            col_scales,
            scratch,
        ),
    }
}

fn unscale_duals_and_rcs(
    duals: dual::DeferredDuals,
    inv_sigma: &number::Rational,
    sigma: &number::Rational,
    rows: &[crate::MirrorRow],
    col_scales: &[number::Rational],
    reusable_fixed_x: Option<rational::FixedDenomGcd>,
    scratch: &mut rational::GcdScratch,
) -> Result<(Vec<number::Rational>, Vec<number::Rational>), crate::LpError> {
    match duals {
        dual::DeferredDuals::VerifiedOnly => Ok((Vec::new(), Vec::new())),
        dual::DeferredDuals::Small {
            y_nonbasic,
            rc_nums,
            y_den,
        } => {
            if y_den <= 0 {
                return Err(crate::LpError::Overflow);
            }
            let mut y_den_big: Option<num_bigint::BigInt> = None;
            let mut out_duals = vec![number::Rational::zero(); rows.len()];
            for (r_idx, y_num) in y_nonbasic {
                if y_num == 0 {
                    continue;
                }
                let Some(row) = rows.get(r_idx) else {
                    continue;
                };
                let ratio = scale_ratio(&row.scale, inv_sigma);
                if let Some(dst) = out_duals.get_mut(r_idx) {
                    *dst = reduce_i128_mul_ratio(
                        y_num,
                        y_den,
                        &mut y_den_big,
                        ratio.as_ref(),
                        scratch,
                    )?;
                }
            }
            let mut out_rcs = Vec::with_capacity(rc_nums.len());
            for (rc_num, cs) in rc_nums.into_iter().zip(col_scales) {
                if rc_num == 0 {
                    out_rcs.push(number::Rational::zero());
                    continue;
                }
                let ratio = scale_ratio(cs, inv_sigma);
                out_rcs.push(reduce_i128_mul_ratio(
                    rc_num,
                    y_den,
                    &mut y_den_big,
                    ratio.as_ref(),
                    scratch,
                )?);
            }
            Ok((out_duals, out_rcs))
        }
        dual::DeferredDuals::Big {
            y_nonbasic,
            rc_nums,
            y_den,
        } => big::unscale_big_duals_and_rcs(
            big::BigDualWitness {
                y_nonbasic,
                rc_nums,
                y_den,
            },
            inv_sigma,
            sigma,
            rows,
            col_scales,
            reusable_fixed_x,
            scratch,
        ),
    }
}

fn reduce_i128_div_scale(
    num: i128,
    den: i128,
    den_big: &mut Option<num_bigint::BigInt>,
    scale: &number::Rational,
    scratch: &mut rational::GcdScratch,
) -> Result<number::Rational, crate::LpError> {
    if num == 0 {
        return Ok(number::Rational::zero());
    }
    if let Some((sn, sd)) = scale.as_ratio_i128()
        && let (Some(n), Some(d)) = (num.checked_mul(sd), den.checked_mul(sn))
    {
        return number::Rational::new(n, d).map_err(|_| crate::LpError::Overflow);
    }
    let db = den_big.get_or_insert_with(|| num_bigint::BigInt::from(den));
    let scale_big = scale.to_big_rational();
    let n = num_bigint::BigInt::from(num) * scale_big.denom();
    let d = &*db * scale_big.numer();
    number::Rational::from_bigint_parts_with_scratch(n, d, scratch)
        .map_err(|_| crate::LpError::Overflow)
}

fn reduce_i128_mul_ratio(
    num: i128,
    den: i128,
    den_big: &mut Option<num_bigint::BigInt>,
    ratio: &number::Rational,
    scratch: &mut rational::GcdScratch,
) -> Result<number::Rational, crate::LpError> {
    if num == 0 || ratio.is_zero() {
        return Ok(number::Rational::zero());
    }
    if let Some((rn, rd)) = ratio.as_ratio_i128()
        && let (Some(n), Some(d)) = (num.checked_mul(rn), den.checked_mul(rd))
    {
        return number::Rational::new(n, d).map_err(|_| crate::LpError::Overflow);
    }
    let db = den_big.get_or_insert_with(|| num_bigint::BigInt::from(den));
    let ratio_big = ratio.to_big_rational();
    let n = num_bigint::BigInt::from(num) * ratio_big.numer();
    let d = &*db * ratio_big.denom();
    number::Rational::from_bigint_parts_with_scratch(n, d, scratch)
        .map_err(|_| crate::LpError::Overflow)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use num_traits::One as _;

    use milp_core::scale as core_scale;
    use milp_exact::number;

    use crate::verify::{dual, unscale};

    fn assert_rational_bit_exact(got: &number::Rational, expected: &number::Rational, label: &str) {
        assert_eq!(got, expected, "{label}");
        let gb = got.to_big_rational();
        let eb = expected.to_big_rational();
        assert_eq!(gb.numer(), eb.numer(), "{label} numer");
        assert_eq!(gb.denom(), eb.denom(), "{label} denom");
    }

    fn eager_unscale(
        primal: super::DeferredPrimal,
        duals: dual::DeferredDuals,
        sense: crate::LpSense,
        rescale: &core_scale::ObjectiveRescale,
        rows: &[crate::MirrorRow],
        col_scales: &[number::Rational],
    ) -> super::UnscaledSolutionParts {
        let crate::verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num,
            common_den,
        } = primal.into_scaled().expect("into_scaled")
        else {
            panic!("expected scaled primal");
        };
        let mut scratch = milp_exact::rational::GcdScratch::new();
        let objective_min = crate::verify::rational_from_owned_big_pair_with_scratch(
            objective_min_num,
            &common_den,
            &mut scratch,
        )
        .expect("reduce objective");
        let scaled_primals: Vec<number::Rational> = primal_nums
            .into_iter()
            .map(|n| {
                crate::verify::rational_from_owned_big_pair_with_scratch(
                    n,
                    &common_den,
                    &mut scratch,
                )
                .expect("reduce primal")
            })
            .collect();
        let d_check = duals.materialize(rows.len()).expect("materialize dual");
        let crate::verify::DualCheck::Exact {
            duals_min,
            reduced_costs_min,
        } = d_check
        else {
            panic!("expected exact dual");
        };

        let sign = match sense {
            crate::LpSense::Minimize => number::Rational::one(),
            crate::LpSense::Maximize => number::Rational::from(-1_i128),
        };
        let sigma = rescale.sigma();
        let scale_dual = |v: number::Rational, sf: &number::Rational| {
            if v.is_zero() {
                number::Rational::zero()
            } else {
                v * ((&sign * sf).checked_div(sigma).unwrap())
            }
        };
        let out_duals = duals_min
            .into_iter()
            .zip(rows)
            .map(|(y, r)| scale_dual(y, &r.scale))
            .collect();
        let out_rcs = reduced_costs_min
            .into_iter()
            .zip(col_scales)
            .map(|(rc, cs)| scale_dual(rc, cs))
            .collect();
        let out_primals = scaled_primals
            .into_iter()
            .zip(col_scales)
            .map(|(x, cs)| x.checked_div(cs).unwrap())
            .collect();
        let out_obj = rescale.unscale(&objective_min).unwrap();
        super::UnscaledSolutionParts {
            objective: out_obj,
            primals: out_primals,
            duals: out_duals,
            reduced_costs: out_rcs,
        }
    }

    #[test]
    fn fused_unscale_matches_eager_bit_for_bit_across_scales_senses_and_widths() {
        let row_scale_sets = [
            vec![
                number::Rational::from(1_i128),
                number::Rational::from(3_i128),
                number::Rational::new(2, 5).unwrap(),
            ],
            vec![
                number::Rational::new(7, 4).unwrap(),
                number::Rational::new(1, 6).unwrap(),
                number::Rational::from(11_i128),
            ],
        ];
        let col_scale_sets = [
            vec![
                number::Rational::from(1_i128),
                number::Rational::from(2_i128),
                number::Rational::new(3, 7).unwrap(),
                number::Rational::from(5_i128),
            ],
            vec![
                number::Rational::new(5, 3).unwrap(),
                number::Rational::from(1_i128),
                number::Rational::from(4_i128),
                number::Rational::new(2, 9).unwrap(),
            ],
        ];
        let sigmas = [
            number::Rational::from(1_i128),
            number::Rational::from(6_i128),
            number::Rational::new(4, 9).unwrap(),
        ];
        let constants = [
            number::Rational::zero(),
            number::Rational::new(-13, 5).unwrap(),
        ];

        for sense in [crate::LpSense::Minimize, crate::LpSense::Maximize] {
            for r_scales in &row_scale_sets {
                let rows: Vec<crate::MirrorRow> = r_scales
                    .iter()
                    .map(|s| crate::MirrorRow {
                        terms: Vec::new(),
                        range: None,
                        scale: s.clone(),
                    })
                    .collect();
                for c_scales in &col_scale_sets {
                    for sigma in &sigmas {
                        for constant in &constants {
                            let rescale = core_scale::ObjectiveRescale::new(
                                sense.to_raw(),
                                sigma.clone(),
                                constant.clone(),
                            );

                            // Small (i128) case.
                            let p_small = unscale::DeferredPrimal::Small {
                                nonbasic_vals: vec![0, 4, 0, -3],
                                col_to_basic: vec![0, u32::MAX, 1, u32::MAX],
                                x_b_nums: vec![6, -10],
                                objective_min_num: 14,
                                x_den: 12,
                            };
                            let d_small = dual::DeferredDuals::Small {
                                y_nonbasic: vec![(0, 6), (2, -9)],
                                rc_nums: vec![0, 12, 0, -18],
                                y_den: 12,
                            };
                            let got_s = unscale::unscale_and_reduce_basis(
                                p_small.clone(),
                                d_small.clone(),
                                sense,
                                &rescale,
                                &rows,
                                c_scales,
                            )
                            .unwrap();
                            let exp_s =
                                eager_unscale(p_small, d_small, sense, &rescale, &rows, c_scales);
                            assert_rational_bit_exact(&got_s.objective, &exp_s.objective, "s obj");
                            for (i, (g, e)) in got_s.primals.iter().zip(&exp_s.primals).enumerate()
                            {
                                assert_rational_bit_exact(g, e, &format!("s p[{i}]"));
                            }
                            for (i, (g, e)) in got_s.duals.iter().zip(&exp_s.duals).enumerate() {
                                assert_rational_bit_exact(g, e, &format!("s d[{i}]"));
                            }
                            for (i, (g, e)) in got_s
                                .reduced_costs
                                .iter()
                                .zip(&exp_s.reduced_costs)
                                .enumerate()
                            {
                                assert_rational_bit_exact(g, e, &format!("s rc[{i}]"));
                            }

                            // Big (>128-bit) unreduced case with common factors and unperturbed rc.
                            let common = (num_bigint::BigInt::one() << 140_u32) + 17_i64;
                            let big_den = num_bigint::BigInt::from(12_i64) * &common;
                            let p_big = unscale::DeferredPrimal::Big {
                                nonbasic_vals: vec![0, 4, 0, -3],
                                col_to_basic: vec![0, u32::MAX, 1, u32::MAX],
                                x_b_nums: vec![
                                    num_bigint::BigInt::from(6_i64) * &common,
                                    num_bigint::BigInt::from(-10_i64) * &common,
                                ],
                                objective_min_num: num_bigint::BigInt::from(14_i64) * &common,
                                x_den: big_den.clone(),
                            };
                            let d_big = dual::DeferredDuals::Big {
                                y_nonbasic: vec![
                                    (0, num_bigint::BigInt::from(6_i64) * &common),
                                    (2, num_bigint::BigInt::from(-9_i64) * &common),
                                ],
                                rc_nums: vec![
                                    dual::RcEntry::Zero,
                                    dual::RcEntry::Unperturbed(7),
                                    dual::RcEntry::Scaled(
                                        num_bigint::BigInt::from(18_i64) * &common,
                                    ),
                                    dual::RcEntry::Scaled(
                                        num_bigint::BigInt::from(-12_i64) * &common,
                                    ),
                                ],
                                y_den: big_den,
                            };
                            let got_b = unscale::unscale_and_reduce_basis(
                                p_big.clone(),
                                d_big.clone(),
                                sense,
                                &rescale,
                                &rows,
                                c_scales,
                            )
                            .unwrap();
                            let exp_b =
                                eager_unscale(p_big, d_big, sense, &rescale, &rows, c_scales);
                            assert_rational_bit_exact(&got_b.objective, &exp_b.objective, "b obj");
                            for (i, (g, e)) in got_b.primals.iter().zip(&exp_b.primals).enumerate()
                            {
                                assert_rational_bit_exact(g, e, &format!("b p[{i}]"));
                            }
                            for (i, (g, e)) in got_b.duals.iter().zip(&exp_b.duals).enumerate() {
                                assert_rational_bit_exact(g, e, &format!("b d[{i}]"));
                            }
                            for (i, (g, e)) in got_b
                                .reduced_costs
                                .iter()
                                .zip(&exp_b.reduced_costs)
                                .enumerate()
                            {
                                assert_rational_bit_exact(g, e, &format!("b rc[{i}]"));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn into_scaled_rejects_out_of_bounds_basic_slot() {
        let p_small = unscale::DeferredPrimal::Small {
            nonbasic_vals: vec![0, 1],
            col_to_basic: vec![0, 1],
            x_b_nums: vec![5],
            objective_min_num: 5,
            x_den: 2,
        };
        assert_eq!(
            p_small
                .into_scaled()
                .unwrap_err()
                .engine_fault()
                .unwrap()
                .at(),
            "unscale::basic_primal"
        );

        let p_big = unscale::DeferredPrimal::Big {
            nonbasic_vals: vec![0, 1],
            col_to_basic: vec![0, 3],
            x_b_nums: vec![num_bigint::BigInt::from(5_i64)],
            objective_min_num: num_bigint::BigInt::from(5_i64),
            x_den: num_bigint::BigInt::from(2_i64),
        };
        assert_eq!(
            p_big
                .into_scaled()
                .unwrap_err()
                .engine_fault()
                .unwrap()
                .at(),
            "unscale::basic_primal"
        );
    }

    #[test]
    fn into_scaled_small_handles_i128_mul_overflow() {
        let nb_pos = 1_000_000_000_i64;
        let nb_neg = -1_000_000_000_i64;
        let x_den = i128::MAX;
        assert!(i128::from(nb_pos).checked_mul(x_den).is_none());
        let p_small = unscale::DeferredPrimal::Small {
            nonbasic_vals: vec![nb_pos, nb_neg],
            col_to_basic: vec![u32::MAX, u32::MAX],
            x_b_nums: Vec::new(),
            objective_min_num: 0,
            x_den,
        };
        let crate::verify::PrimalCheck::Scaled {
            primal_nums,
            common_den,
            ..
        } = p_small.into_scaled().expect("into_scaled handles overflow")
        else {
            panic!("expected scaled primal");
        };
        let den_big = num_bigint::BigInt::from(x_den);
        assert_eq!(common_den, den_big);
        assert_eq!(
            primal_nums.first(),
            Some(&(&den_big * num_bigint::BigInt::from(nb_pos)))
        );
        assert_eq!(
            primal_nums.get(1),
            Some(&(&den_big * num_bigint::BigInt::from(nb_neg)))
        );
    }

    #[test]
    fn unscale_big_rejects_negative_denominators() {
        let rows = [crate::MirrorRow {
            terms: Vec::new(),
            range: None,
            scale: number::Rational::one(),
        }];
        let col_scales = [number::Rational::one()];
        let rescale = core_scale::ObjectiveRescale::new(
            crate::LpSense::Minimize.to_raw(),
            number::Rational::one(),
            number::Rational::zero(),
        );
        let neg_den = num_bigint::BigInt::from(-6_i64);
        let pos_den = num_bigint::BigInt::from(6_i64);

        let p_neg = unscale::DeferredPrimal::Big {
            nonbasic_vals: vec![0],
            col_to_basic: vec![0],
            x_b_nums: vec![num_bigint::BigInt::from(5_i64)],
            objective_min_num: num_bigint::BigInt::from(5_i64),
            x_den: neg_den.clone(),
        };
        let d_ok = dual::DeferredDuals::VerifiedOnly;
        assert!(
            unscale::unscale_and_reduce_basis(
                p_neg,
                d_ok,
                crate::LpSense::Minimize,
                &rescale,
                &rows,
                &col_scales,
            )
            .is_err()
        );

        let p_ok = unscale::DeferredPrimal::Big {
            nonbasic_vals: vec![0],
            col_to_basic: vec![0],
            x_b_nums: vec![num_bigint::BigInt::from(5_i64)],
            objective_min_num: num_bigint::BigInt::from(5_i64),
            x_den: pos_den,
        };
        let d_neg = dual::DeferredDuals::Big {
            y_nonbasic: vec![(0, num_bigint::BigInt::from(3_i64))],
            rc_nums: vec![dual::RcEntry::Zero],
            y_den: neg_den,
        };
        assert!(
            unscale::unscale_and_reduce_basis(
                p_ok,
                d_neg,
                crate::LpSense::Minimize,
                &rescale,
                &rows,
                &col_scales,
            )
            .is_err()
        );
    }

    #[test]
    fn fused_unscale_big_sigma_gt_64_bits_matches_eager() {
        let sigma_n =
            num_bigint::BigInt::from(3_i64) * ((num_bigint::BigInt::one() << 66_u32) + 1_i64);
        assert!(sigma_n.bits() > 64);
        let sigma =
            number::Rational::from_bigint_parts(sigma_n, num_bigint::BigInt::one()).expect("sigma");
        let rows = [
            crate::MirrorRow {
                terms: Vec::new(),
                range: None,
                scale: number::Rational::one(),
            },
            crate::MirrorRow {
                terms: Vec::new(),
                range: None,
                scale: number::Rational::from(3_i128),
            },
        ];
        let col_scales = [number::Rational::from(3_i128), number::Rational::one()];
        let rescale = core_scale::ObjectiveRescale::new(
            crate::LpSense::Minimize.to_raw(),
            sigma,
            number::Rational::zero(),
        );
        let common = (num_bigint::BigInt::one() << 132_u32) + 9_i64;
        let big_den = num_bigint::BigInt::from(12_i64) * &common;
        let p_big = unscale::DeferredPrimal::Big {
            nonbasic_vals: vec![0, 2],
            col_to_basic: vec![0, u32::MAX],
            x_b_nums: vec![num_bigint::BigInt::from(18_i64) * &common],
            objective_min_num: num_bigint::BigInt::from(14_i64) * &common,
            x_den: big_den.clone(),
        };
        let d_big = dual::DeferredDuals::Big {
            y_nonbasic: vec![
                (0, num_bigint::BigInt::from(6_i64) * &common),
                (1, num_bigint::BigInt::from(9_i64) * &common),
            ],
            rc_nums: vec![
                dual::RcEntry::Scaled(num_bigint::BigInt::from(15_i64) * &common),
                dual::RcEntry::Scaled(num_bigint::BigInt::from(-6_i64) * &common),
            ],
            y_den: big_den,
        };
        let got = unscale::unscale_and_reduce_basis(
            p_big.clone(),
            d_big.clone(),
            crate::LpSense::Minimize,
            &rescale,
            &rows,
            &col_scales,
        )
        .expect("unscale succeeds");
        let exp = eager_unscale(
            p_big,
            d_big,
            crate::LpSense::Minimize,
            &rescale,
            &rows,
            &col_scales,
        );
        assert_rational_bit_exact(&got.objective, &exp.objective, "gt64 obj");
        for (i, (g, e)) in got.primals.iter().zip(&exp.primals).enumerate() {
            assert_rational_bit_exact(g, e, &format!("gt64 p[{i}]"));
        }
        for (i, (g, e)) in got.duals.iter().zip(&exp.duals).enumerate() {
            assert_rational_bit_exact(g, e, &format!("gt64 d[{i}]"));
        }
        for (i, (g, e)) in got.reduced_costs.iter().zip(&exp.reduced_costs).enumerate() {
            assert_rational_bit_exact(g, e, &format!("gt64 rc[{i}]"));
        }
    }
}
