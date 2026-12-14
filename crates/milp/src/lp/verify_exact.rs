//! Exact `i128` fast-path and common-denominator `BigInt` primal and dual verification
//! for [`crate::lp`].

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;

use crate::lp;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NeedDuals {
    Yes,
    ScaledOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SteeringMode {
    ExactOnly,
    AllowSteered,
}

#[derive(Clone, Copy)]
pub(crate) struct ActiveCol {
    pub(crate) lower: i64,
    pub(crate) upper: i64,
    pub(crate) free_lower: bool,
    pub(crate) free_upper: bool,
}

#[derive(Clone)]
pub(crate) struct RowInfo<'a> {
    pub(crate) terms: &'a [(usize, i64)],
    pub(crate) range: Option<domain::Range>,
    pub(crate) box_lower: i64,
    pub(crate) box_upper: i64,
    pub(crate) free_lower: bool,
    pub(crate) free_upper: bool,
}

pub(crate) struct EvalContext<'a> {
    pub(crate) cols: &'a [ActiveCol],
    pub(crate) rows: &'a [RowInfo<'a>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) col_statuses: &'a [simplex_snapshot::Status],
    pub(crate) row_statuses: &'a [simplex_snapshot::Status],
    pub(crate) col_to_basic: &'a [u32],
    pub(crate) nonbasic_rows: &'a [u32],
    pub(crate) need_duals: NeedDuals,
}

pub(crate) enum PrimalCheck {
    Exact {
        scaled_primals: Vec<number::Rational>,
        objective_min: number::Rational,
    },
    Scaled {
        primal_nums: Vec<BigInt>,
        objective_min_num: BigInt,
        common_den: BigInt,
    },
}

#[derive(Clone, Copy)]
enum SignClass {
    Zero,
    Positive,
    Negative,
}

impl SignClass {
    const fn of_i128(v: i128) -> Self {
        if v == 0 {
            Self::Zero
        } else if v > 0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    fn of_big(v: &BigInt) -> Self {
        if v.is_zero() {
            Self::Zero
        } else if v.is_positive() {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

pub(crate) fn make_row_info<'a>(
    row: &'a lp::session::MirrorRow,
    cols: &[ActiveCol],
) -> Option<RowInfo<'a>> {
    let Some(range) = row.range else {
        return Some(RowInfo {
            terms: &row.terms,
            range: None,
            box_lower: 0,
            box_upper: 0,
            free_lower: false,
            free_upper: false,
        });
    };

    let mut low = 0_i128;
    let mut high = 0_i128;
    let (mut st_lo, mut st_hi) = (false, false);
    for &(c_idx, coeff) in &row.terms {
        let col = cols.get(c_idx)?;
        let at_lo = i128::from(coeff).checked_mul(i128::from(col.lower))?;
        let at_hi = i128::from(coeff).checked_mul(i128::from(col.upper))?;
        low = low.saturating_add(at_lo.min(at_hi));
        high = high.saturating_add(at_lo.max(at_hi));
        let (to_lo, to_hi) = if coeff < 0 {
            (col.free_upper, col.free_lower)
        } else {
            (col.free_lower, col.free_upper)
        };
        st_lo |= to_lo;
        st_hi |= to_hi;
    }

    let limit = i128::from(domain::BOUND_LIMIT);
    let sides_lo = st_lo || low < -limit;
    let sides_hi = st_hi || high > limit;
    let (own_lo, own_hi) = range.bounds();
    let req_lo = own_lo.map_or(low, i128::from);
    let req_hi = own_hi.map_or(high, i128::from);
    let mut lower = req_lo.max(low);
    let mut upper = req_hi.min(high);
    if lower > upper && req_lo > high && st_hi {
        upper = lower;
    } else if lower > upper && req_hi < low && st_lo {
        lower = upper;
    }
    let free_lower = sides_lo && own_lo.is_none_or(|own| i128::from(own) < low);
    let free_upper = sides_hi && own_hi.is_none_or(|own| i128::from(own) > high);
    let sat = |side: i128, is_free: bool| -> Option<i64> {
        let clamped = if is_free {
            side.clamp(-limit, limit)
        } else {
            side
        };
        i64::try_from(clamped).ok()
    };

    Some(RowInfo {
        terms: &row.terms,
        range: Some(range),
        box_lower: sat(lower, free_lower)?,
        box_upper: sat(upper, free_upper)?,
        free_lower,
        free_upper,
    })
}

pub(crate) fn collect_nonbasic_vals(
    cols: &[ActiveCol],
    col_statuses: &[simplex_snapshot::Status],
    steering: SteeringMode,
) -> Option<Vec<i64>> {
    cols.iter()
        .zip(col_statuses)
        .map(|(col, &status)| assign_nonbasic_i64(col, status, steering))
        .collect()
}

pub(crate) fn assign_nonbasic_i64(
    col: &ActiveCol,
    status: simplex_snapshot::Status,
    steering: SteeringMode,
) -> Option<i64> {
    let allow_steering = steering == SteeringMode::AllowSteered;
    match status {
        simplex_snapshot::Status::Basic => Some(0),
        simplex_snapshot::Status::Lower => {
            if col.free_lower && !allow_steering {
                col.free_upper.then_some(0)
            } else {
                Some(col.lower)
            }
        }
        simplex_snapshot::Status::Upper => {
            if col.free_upper && !allow_steering {
                col.free_lower.then_some(0)
            } else {
                Some(col.upper)
            }
        }
    }
}

pub(crate) fn nonbasic_row_side(
    row: &RowInfo<'_>,
    status: simplex_snapshot::Status,
) -> Option<i64> {
    match status {
        simplex_snapshot::Status::Basic => None,
        simplex_snapshot::Status::Lower => Some(row.box_lower),
        simplex_snapshot::Status::Upper => Some(row.box_upper),
    }
}

pub(crate) fn normalize_positive_den(nums: &mut [BigInt], den: &mut BigInt) {
    if den.is_negative() {
        *den = -&*den;
        for num in nums {
            *num = -&*num;
        }
    }
}

pub(crate) fn rational_from_i128_pair(num: i128, den: i128) -> number::Rational {
    number::Rational::new(num, den).unwrap_or_else(|_| {
        number::Rational::from_bigint_parts(BigInt::from(num), BigInt::from(den))
            .unwrap_or_else(|_| number::Rational::zero())
    })
}

pub(crate) fn rational_from_big_pair(num: &BigInt, den: &BigInt) -> number::Rational {
    if num.is_zero() {
        return number::Rational::zero();
    }
    if num == den {
        return number::Rational::one();
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts(num.clone(), den.clone())
        .unwrap_or_else(|_| number::Rational::zero())
}

pub(crate) fn rational_from_owned_big_pair(num: BigInt, den: &BigInt) -> number::Rational {
    if num.is_zero() {
        return number::Rational::zero();
    }
    if &num == den {
        return number::Rational::one();
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts(num, den.clone())
        .unwrap_or_else(|_| number::Rational::zero())
}

pub(crate) fn verify_primals_fast(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<PrimalCheck> {
    if !x_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = x_den.to_i128()
        && let Some(x_i128) = x_b_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_primals_i128(ctx, nonbasic_vals, &x_i128, den_i128)
    {
        return res;
    }

    verify_primals_big(ctx, nonbasic_vals, x_b_nums, x_den)
}

fn verify_primals_i128(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
) -> Option<Option<PrimalCheck>> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower && nb_val < col.lower) || (!col.free_upper && nb_val > col.upper) {
                return Some(None);
            }
            continue;
        }
        let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
        if !col.free_lower && x_num < i128::from(col.lower).checked_mul(x_den)? {
            return Some(None);
        }
        if !col.free_upper && x_num > i128::from(col.upper).checked_mul(x_den)? {
            return Some(None);
        }
    }

    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut basic_acc = 0_i128;
        let mut nonbasic_acc = 0_i128;
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nonbasic_acc = nonbasic_acc
                        .checked_add(i128::from(coeff).checked_mul(i128::from(nb_val))?)?;
                }
            } else {
                let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if x_num != 0 {
                    basic_acc = basic_acc.checked_add(i128::from(coeff).checked_mul(x_num)?)?;
                }
            }
        }
        let act_scaled = basic_acc.checked_add(nonbasic_acc.checked_mul(x_den)?)?;
        let ok = match range {
            domain::Range::Equal(v) => act_scaled == i128::from(v).checked_mul(x_den)?,
            domain::Range::AtLeast(v) => act_scaled >= i128::from(v).checked_mul(x_den)?,
            domain::Range::AtMost(v) => act_scaled <= i128::from(v).checked_mul(x_den)?,
            domain::Range::Between(b) => {
                act_scaled >= i128::from(b.lower()).checked_mul(x_den)?
                    && act_scaled <= i128::from(b.upper()).checked_mul(x_den)?
            }
        };
        if !ok {
            return Some(None);
        }
    }

    let mut obj_basic = 0_i128;
    let mut obj_nonbasic = 0_i128;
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
                obj_nonbasic =
                    obj_nonbasic.checked_add(i128::from(c).checked_mul(i128::from(nb_val))?)?;
            }
        } else {
            let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if x_num != 0 {
                obj_basic = obj_basic.checked_add(i128::from(c).checked_mul(x_num)?)?;
            }
        }
    }
    let obj_num = obj_nonbasic.checked_mul(x_den)?.checked_add(obj_basic)?;

    if ctx.need_duals == NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                primal_nums.push(BigInt::from(i128::from(nb_val).checked_mul(x_den)?));
            } else {
                let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(BigInt::from(x_num));
            }
        }

        return Some(Some(PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: BigInt::from(obj_num),
            common_den: BigInt::from(x_den),
        }));
    }

    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(rational_from_i128_pair(x_num, x_den));
        }
    }

    Some(Some(PrimalCheck::Exact {
        scaled_primals,
        objective_min: rational_from_i128_pair(obj_num, x_den),
    }))
}

fn verify_primals_big(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<PrimalCheck> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower && nb_val < col.lower) || (!col.free_upper && nb_val > col.upper) {
                return None;
            }
            continue;
        }
        let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
        if (!col.free_lower && *x_num < x_den * col.lower)
            || (!col.free_upper && *x_num > x_den * col.upper)
        {
            return None;
        }
    }

    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut basic_acc = BigInt::zero();
        let mut nb_total = BigInt::zero();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nb_total += BigInt::from(coeff) * BigInt::from(nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if !x_num.is_zero() {
                    basic_acc += x_num * coeff;
                }
            }
        }
        let act_scaled = basic_acc + nb_total * x_den;
        let ok = match range {
            domain::Range::Equal(v) => act_scaled == x_den * v,
            domain::Range::AtLeast(v) => act_scaled >= x_den * v,
            domain::Range::AtMost(v) => act_scaled <= x_den * v,
            domain::Range::Between(b) => {
                act_scaled >= x_den * b.lower() && act_scaled <= x_den * b.upper()
            }
        };
        if !ok {
            return None;
        }
    }

    let mut obj_num = BigInt::zero();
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
                obj_num += (BigInt::from(c) * BigInt::from(nb_val)) * x_den;
            }
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if !x_num.is_zero() {
                obj_num += x_num * c;
            }
        }
    }

    if ctx.need_duals == NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                if nb_val == 0 {
                    primal_nums.push(BigInt::zero());
                } else {
                    primal_nums.push(x_den * nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(x_num.clone());
            }
        }

        return Some(PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: obj_num,
            common_den: x_den.clone(),
        });
    }

    let objective_min = rational_from_owned_big_pair(obj_num, x_den);
    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(rational_from_big_pair(x_num, x_den));
        }
    }

    Some(PrimalCheck::Exact {
        scaled_primals,
        objective_min,
    })
}

fn dual_row_sign_ok(row: &RowInfo<'_>, status: simplex_snapshot::Status, sign: SignClass) -> bool {
    let Some(val) = nonbasic_row_side(row, status) else {
        return false;
    };
    let at_lo = !row.free_lower && val == row.box_lower;
    let at_hi = !row.free_upper && val == row.box_upper;
    match sign {
        SignClass::Zero => true,
        SignClass::Positive => at_lo,
        SignClass::Negative => at_hi,
    }
}

fn rc_sign_ok(col: &ActiveCol, status: simplex_snapshot::Status, sign: SignClass) -> bool {
    if !col.free_lower && !col.free_upper && col.lower == col.upper {
        return true;
    }
    match status {
        simplex_snapshot::Status::Basic => matches!(sign, SignClass::Zero),
        simplex_snapshot::Status::Lower if col.free_lower => matches!(sign, SignClass::Zero),
        simplex_snapshot::Status::Upper if col.free_upper => matches!(sign, SignClass::Zero),
        simplex_snapshot::Status::Lower => !matches!(sign, SignClass::Negative),
        simplex_snapshot::Status::Upper => !matches!(sign, SignClass::Positive),
    }
}

pub(crate) fn verify_duals_fast(
    ctx: &EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<Option<(Vec<number::Rational>, Vec<number::Rational>)>> {
    if !y_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_duals_i128(ctx, &y_i128, den_i128)
    {
        return Some(res);
    }

    verify_duals_big(ctx, y_n_nums, y_den).map(Some)
}

fn verify_duals_i128(
    ctx: &EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<(Vec<number::Rational>, Vec<number::Rational>)>> {
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_i128(y)) {
            return Some(None);
        }
    }

    let mut rc_nums = Vec::with_capacity(ctx.cols.len());
    for &c in ctx.costs_min {
        rc_nums.push(i128::from(c).checked_mul(y_den)?);
    }
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for &(c_idx, coeff) in row.terms {
            let prod = i128::from(coeff).checked_mul(y)?;
            let slot = rc_nums.get_mut(c_idx)?;
            *slot = slot.checked_sub(prod)?;
        }
    }

    for ((col, &status), &rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !rc_sign_ok(col, status, SignClass::of_i128(rc)) {
            return Some(None);
        }
    }

    match ctx.need_duals {
        NeedDuals::ScaledOnly => Some(Some((Vec::new(), Vec::new()))),
        NeedDuals::Yes => {
            let mut duals = vec![number::Rational::zero(); ctx.rows.len()];
            for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = rational_from_i128_pair(y, y_den);
                }
            }
            let rcs = rc_nums
                .into_iter()
                .map(|rc| rational_from_i128_pair(rc, y_den))
                .collect();
            Some(Some((duals, rcs)))
        }
    }
}

fn verify_duals_big(
    ctx: &EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<(Vec<number::Rational>, Vec<number::Rational>)> {
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_big(y)) {
            return None;
        }
    }

    let mut rc_nums: Vec<BigInt> = ctx
        .costs_min
        .iter()
        .map(|&c| BigInt::from(c) * y_den)
        .collect();
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for &(c_idx, coeff) in row.terms {
            if let Some(rc) = rc_nums.get_mut(c_idx) {
                *rc -= y * coeff;
            }
        }
    }

    for ((col, &status), rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !rc_sign_ok(col, status, SignClass::of_big(rc)) {
            return None;
        }
    }

    match ctx.need_duals {
        NeedDuals::ScaledOnly => Some((Vec::new(), Vec::new())),
        NeedDuals::Yes => {
            let mut duals = vec![number::Rational::zero(); ctx.rows.len()];
            for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = rational_from_big_pair(y, y_den);
                }
            }
            let rcs = rc_nums
                .iter()
                .map(|rc| rational_from_big_pair(rc, y_den))
                .collect();
            Some((duals, rcs))
        }
    }
}
