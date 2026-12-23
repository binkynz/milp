//! Arbitrary-precision fused unscaling and single-pass GCD reduction.

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::{number, rational};

use super::single_dual;
use crate::verify::dual;

pub(super) struct BigPrimalWitness {
    pub(super) nonbasic_vals: Vec<i64>,
    pub(super) col_to_basic: Vec<u32>,
    pub(super) x_b_nums: Vec<num_bigint::BigInt>,
    pub(super) objective_min_num: num_bigint::BigInt,
    pub(super) x_den: num_bigint::BigInt,
}

pub(super) struct BigDualWitness {
    pub(super) y_nonbasic: Vec<(usize, num_bigint::BigInt)>,
    pub(super) rc_nums: Vec<dual::RcEntry>,
    pub(super) y_den: num_bigint::BigInt,
}

pub(super) fn unscale_big_primal_and_obj(
    primal: BigPrimalWitness,
    obj_ratio: &number::Rational,
    constant: &number::Rational,
    col_scales: &[number::Rational],
    scratch: &mut rational::GcdScratch,
) -> Result<super::PrimalUnscaleOut, crate::LpError> {
    let BigPrimalWitness {
        nonbasic_vals,
        col_to_basic,
        x_b_nums,
        objective_min_num,
        x_den,
    } = primal;
    if !x_den.is_positive() {
        return Err(crate::LpError::Simplex {
            detail: "exact primal denominator was non-positive".to_owned(),
        });
    }
    let sequential_basic = col_to_basic
        .iter()
        .filter(|&&b| b != u32::MAX)
        .enumerate()
        .all(|(i, &b)| b as usize == i);
    let (mut x_b_iter, x_b_ref) = if sequential_basic {
        (Some(x_b_nums.into_iter()), Vec::new())
    } else {
        (None, x_b_nums)
    };
    let mut fixed_x = rational::FixedDenomGcd::new(x_den.magnitude());
    let mut last_cs_fg: Option<(i128, rational::FixedDenomGcd)> = None;
    let mut primals = Vec::with_capacity(col_to_basic.len());
    for ((&b_slot, &nb_val), cs) in col_to_basic.iter().zip(&nonbasic_vals).zip(col_scales) {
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
            let x_num = match &mut x_b_iter {
                Some(iter) => iter.next().ok_or_else(|| crate::LpError::Simplex {
                    detail: "missing basic primal coordinate".to_owned(),
                })?,
                None => x_b_ref.get(b_slot as usize).cloned().ok_or_else(|| {
                    crate::LpError::Simplex {
                        detail: "missing basic primal coordinate".to_owned(),
                    }
                })?,
            };
            let val = if x_num.is_zero() {
                number::Rational::zero()
            } else if let Some((sn, sd)) = cs.as_ratio_i128() {
                if sn == 1 && sd == 1 {
                    number::Rational::from_bigint_parts_with_fixed_denom(x_num, false, &mut fixed_x)
                        .map_err(|_| crate::LpError::Overflow)?
                } else if sn == -1 && sd == 1 {
                    number::Rational::from_bigint_parts_with_fixed_denom(x_num, true, &mut fixed_x)
                        .map_err(|_| crate::LpError::Overflow)?
                } else if sn == 1 {
                    let num = mul_owned_bigint_i128_opt(x_num, sd);
                    number::Rational::from_bigint_parts_with_fixed_denom(num, false, &mut fixed_x)
                        .map_err(|_| crate::LpError::Overflow)?
                } else if sn == -1 {
                    let num = mul_owned_bigint_i128_opt(x_num, sd);
                    number::Rational::from_bigint_parts_with_fixed_denom(num, true, &mut fixed_x)
                        .map_err(|_| crate::LpError::Overflow)?
                } else if sd == 1 {
                    let fg = match &mut last_cs_fg {
                        Some((cached_sn, cached_fg)) if *cached_sn == sn => cached_fg,
                        slot => {
                            let den_scaled = mul_bigint_i128_opt(&x_den, sn);
                            let (_, fg) = slot
                                .insert((sn, rational::FixedDenomGcd::new(den_scaled.magnitude())));
                            fg
                        }
                    };
                    number::Rational::from_bigint_parts_with_fixed_denom(x_num, sn < 0, fg)
                        .map_err(|_| crate::LpError::Overflow)?
                } else {
                    let num = mul_owned_bigint_i128_opt(x_num, sd);
                    let den = mul_bigint_i128_opt(&x_den, sn);
                    number::Rational::from_bigint_parts_with_scratch(num, den, scratch)
                        .map_err(|_| crate::LpError::Overflow)?
                }
            } else {
                let cs_big = cs.to_big_rational();
                let num = mul_owned_bigint_opt(x_num, cs_big.denom());
                let den = &x_den * cs_big.numer();
                number::Rational::from_bigint_parts_with_scratch(num, den, scratch)
                    .map_err(|_| crate::LpError::Overflow)?
            };
            primals.push(val);
        }
    }
    let oriented = if objective_min_num.is_zero() {
        number::Rational::zero()
    } else if let Some((rn, rd)) = obj_ratio.as_ratio_i128() {
        if rn == 1 && rd == 1 {
            number::Rational::from_bigint_parts_with_fixed_denom(
                objective_min_num,
                false,
                &mut fixed_x,
            )
            .map_err(|_| crate::LpError::Overflow)?
        } else if rn == -1 && rd == 1 {
            number::Rational::from_bigint_parts_with_fixed_denom(
                objective_min_num,
                true,
                &mut fixed_x,
            )
            .map_err(|_| crate::LpError::Overflow)?
        } else {
            let num = mul_owned_bigint_i128_opt(objective_min_num, rn);
            let den = mul_owned_bigint_i128_opt(x_den, rd);
            number::Rational::from_bigint_parts_with_scratch(num, den, scratch)
                .map_err(|_| crate::LpError::Overflow)?
        }
    } else {
        let obj_ratio_big = obj_ratio.to_big_rational();
        let num = mul_owned_bigint_opt(objective_min_num, obj_ratio_big.numer());
        let den = if obj_ratio_big.denom().is_one() {
            x_den
        } else {
            &x_den * obj_ratio_big.denom()
        };
        number::Rational::from_bigint_parts_with_scratch(num, den, scratch)
            .map_err(|_| crate::LpError::Overflow)?
    };
    Ok((primals, oriented + constant, Some(fixed_x)))
}

pub(super) fn unscale_big_duals_and_rcs(
    duals: BigDualWitness,
    inv_sigma: &number::Rational,
    sigma: &number::Rational,
    rows: &[crate::MirrorRow],
    col_scales: &[number::Rational],
    reusable_fixed_x: Option<rational::FixedDenomGcd>,
    scratch: &mut rational::GcdScratch,
) -> Result<(Vec<number::Rational>, Vec<number::Rational>), crate::LpError> {
    let BigDualWitness {
        y_nonbasic,
        rc_nums,
        y_den,
    } = duals;
    if !y_den.is_positive() {
        return Err(crate::LpError::Overflow);
    }
    let sigma_big = sigma.to_big_rational();
    let sigma_n = sigma_big.numer();
    let fixed_y = match reusable_fixed_x {
        Some(fx) if fx.denom() == y_den.magnitude() => fx,
        _ => rational::FixedDenomGcd::new(y_den.magnitude()),
    };
    let inv_sigma_i128 = inv_sigma.as_ratio_i128();
    let mut unscaler = BigDualUnscaler {
        y_den: &y_den,
        sigma_n,
        sigma_n_i128: sigma_n.to_i128(),
        sigma_n_small: !sigma_n.is_one() && sigma_n.bits() <= 64,
        fixed_y,
        fixed_y_sigma: None,
        scratch,
    };

    let mut out_duals = vec![number::Rational::zero(); rows.len()];
    let mut num_slot = vec![None; rows.len()];
    for (slot, (r_idx, y_num)) in y_nonbasic.iter().enumerate() {
        if y_num.is_zero() {
            continue;
        }
        let Some(row) = rows.get(*r_idx) else {
            continue;
        };
        if let (Some(dst), Some(num_dst)) = (out_duals.get_mut(*r_idx), num_slot.get_mut(*r_idx)) {
            *dst =
                unscaler.reduce_mul_scale(y_num.clone(), &row.scale, inv_sigma, inv_sigma_i128)?;
            *num_dst = Some(slot);
        }
    }

    let links = (!unscaler.y_den.is_one())
        .then(|| single_dual::Links::build(rows, &out_duals, rc_nums.len(), inv_sigma));
    let y_num_of_row = |row: usize| {
        let slot = (*num_slot.get(row)?)?;
        y_nonbasic.get(slot).map(|(_, num)| num)
    };
    let mut out_rcs = Vec::with_capacity(rc_nums.len());
    for (col, (entry, cs)) in rc_nums.into_iter().zip(col_scales).enumerate() {
        match entry {
            dual::RcEntry::Zero => out_rcs.push(number::Rational::zero()),
            dual::RcEntry::Unperturbed(c) => {
                let ratio = super::scale_ratio(cs, inv_sigma);
                out_rcs.push(number::Rational::from(i128::from(c)) * ratio.as_ref());
            }
            dual::RcEntry::Scaled(rc_num) => {
                let pinned = links.as_ref().and_then(|l| {
                    l.reduce(col, &rc_num, unscaler.y_den, y_num_of_row, cs, inv_sigma)
                });
                out_rcs.push(match pinned {
                    Some(rc) => rc,
                    None => unscaler.reduce_mul_scale(rc_num, cs, inv_sigma, inv_sigma_i128)?,
                });
            }
        }
    }
    Ok((out_duals, out_rcs))
}

struct BigDualUnscaler<'a> {
    y_den: &'a num_bigint::BigInt,
    sigma_n: &'a num_bigint::BigInt,
    sigma_n_i128: Option<i128>,
    sigma_n_small: bool,
    fixed_y: rational::FixedDenomGcd,
    fixed_y_sigma: Option<rational::FixedDenomGcd>,
    scratch: &'a mut rational::GcdScratch,
}

impl BigDualUnscaler<'_> {
    fn reduce_mul_scale(
        &mut self,
        num: num_bigint::BigInt,
        scale: &number::Rational,
        inv_sigma: &number::Rational,
        inv_sigma_i128: Option<(i128, i128)>,
    ) -> Result<number::Rational, crate::LpError> {
        if num.is_zero() || scale.is_zero() {
            return Ok(number::Rational::zero());
        }
        if let (Some(s), Some((in_n, in_d))) = (scale.as_i128(), inv_sigma_i128) {
            let scaled_n = if let Some(factor) = in_n.checked_mul(s) {
                mul_owned_bigint_i128_opt(num, factor)
            } else {
                mul_owned_bigint_i128_opt(mul_owned_bigint_i128_opt(num, in_n), s)
            };
            let fg = if in_d == 1 {
                &mut self.fixed_y
            } else {
                self.fixed_y_sigma.get_or_insert_with(|| {
                    rational::FixedDenomGcd::new((self.y_den * self.sigma_n).magnitude())
                })
            };
            return number::Rational::from_bigint_parts_with_fixed_denom(scaled_n, false, fg)
                .map_err(|_| crate::LpError::Overflow);
        }
        if inv_sigma_i128 == Some((-1, 1)) {
            return self.reduce_mul_ratio(-num, scale);
        }
        let ratio = super::scale_ratio(scale, inv_sigma);
        self.reduce_mul_ratio(num, ratio.as_ref())
    }

    fn reduce_mul_ratio(
        &mut self,
        num: num_bigint::BigInt,
        ratio: &number::Rational,
    ) -> Result<number::Rational, crate::LpError> {
        if num.is_zero() || ratio.is_zero() {
            return Ok(number::Rational::zero());
        }
        if let Some((rn, rd)) = ratio.as_ratio_i128() {
            if rd == 1 {
                let scaled_n = mul_owned_bigint_i128_opt(num, rn);
                return number::Rational::from_bigint_parts_with_fixed_denom(
                    scaled_n,
                    false,
                    &mut self.fixed_y,
                )
                .map_err(|_| crate::LpError::Overflow);
            }
            if let Some(sn) = self.sigma_n_i128 {
                if rd == sn {
                    let scaled_n = mul_owned_bigint_i128_opt(num, rn);
                    let fg = self.fixed_y_sigma.get_or_insert_with(|| {
                        rational::FixedDenomGcd::new((self.y_den * self.sigma_n).magnitude())
                    });
                    return number::Rational::from_bigint_parts_with_fixed_denom(
                        scaled_n, false, fg,
                    )
                    .map_err(|_| crate::LpError::Overflow);
                }
                if self.sigma_n_small && sn % rd == 0 {
                    let q = sn / rd;
                    let scaled_n = if let Some(factor) = rn.checked_mul(q) {
                        mul_owned_bigint_i128_opt(num, factor)
                    } else {
                        mul_owned_bigint_i128_opt(mul_owned_bigint_i128_opt(num, rn), q)
                    };
                    let fg = self.fixed_y_sigma.get_or_insert_with(|| {
                        rational::FixedDenomGcd::new((self.y_den * self.sigma_n).magnitude())
                    });
                    return number::Rational::from_bigint_parts_with_fixed_denom(
                        scaled_n, false, fg,
                    )
                    .map_err(|_| crate::LpError::Overflow);
                }
            }
            let scaled_n = mul_owned_bigint_i128_opt(num, rn);
            let scaled_d = self.y_den * rd;
            return number::Rational::from_bigint_parts_with_scratch(
                scaled_n,
                scaled_d,
                self.scratch,
            )
            .map_err(|_| crate::LpError::Overflow);
        }
        let ratio_big = ratio.to_big_rational();
        let r_n = ratio_big.numer();
        let r_d = ratio_big.denom();
        if r_d.is_one() {
            let scaled_n = mul_owned_bigint_opt(num, r_n);
            return number::Rational::from_bigint_parts_with_fixed_denom(
                scaled_n,
                false,
                &mut self.fixed_y,
            )
            .map_err(|_| crate::LpError::Overflow);
        }
        let shares_sigma =
            r_d == self.sigma_n || (self.sigma_n_small && (self.sigma_n % r_d).is_zero());
        if shares_sigma {
            let scaled_n = if r_d == self.sigma_n {
                mul_owned_bigint_opt(num, r_n)
            } else {
                let factor = r_n * (self.sigma_n / r_d);
                mul_owned_bigint_opt(num, &factor)
            };
            let fg = self.fixed_y_sigma.get_or_insert_with(|| {
                rational::FixedDenomGcd::new((self.y_den * self.sigma_n).magnitude())
            });
            return number::Rational::from_bigint_parts_with_fixed_denom(scaled_n, false, fg)
                .map_err(|_| crate::LpError::Overflow);
        }
        let scaled_n = mul_owned_bigint_opt(num, r_n);
        let scaled_d = self.y_den * r_d;
        number::Rational::from_bigint_parts_with_scratch(scaled_n, scaled_d, self.scratch)
            .map_err(|_| crate::LpError::Overflow)
    }
}

#[inline]
fn mul_bigint_i128_opt(lhs: &num_bigint::BigInt, rhs: i128) -> num_bigint::BigInt {
    match rhs {
        1 => lhs.clone(),
        -1 => -lhs,
        _ => lhs * rhs,
    }
}

#[inline]
fn mul_owned_bigint_i128_opt(lhs: num_bigint::BigInt, rhs: i128) -> num_bigint::BigInt {
    match rhs {
        1 => lhs,
        -1 => -lhs,
        _ => lhs * rhs,
    }
}

#[inline]
fn mul_owned_bigint_opt(lhs: num_bigint::BigInt, rhs: &num_bigint::BigInt) -> num_bigint::BigInt {
    if rhs.is_one() {
        lhs
    } else if rhs.is_negative() && rhs.magnitude().is_one() {
        -lhs
    } else {
        lhs * rhs
    }
}
