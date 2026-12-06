//! Scaled primal, dual, and complementarity tolerance arithmetic and free-side steering.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, and Daniel G. Espinoza (2007), "Exact
//!   solutions to linear programming problems", Operations Research Letters 35(6):693-699.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::rational;

use crate::checker::{self, lp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColumnFixity {
    Free,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideSteer {
    Owned,
    Steering,
}

#[derive(Clone, Debug)]
struct PrimalSlacks {
    outside: BigInt,
    position: BigInt,
    val_shift: u32,
}

struct ClippedRow {
    sides: (bool, bool),
    written: (Option<i64>, Option<i64>),
    bounds: (i64, i64),
}

pub(super) fn reduced_diff(
    d_num: &BigInt,
    y_shift: u32,
    claimed: rational::Dyadic,
) -> (BigInt, u32) {
    if claimed.mantissa == 0 {
        return (d_num.abs(), y_shift);
    }
    let net = i64::from(claimed.exponent) + i64::from(y_shift);
    if net >= 0 {
        ((d_num - claimed.scaled_to(y_shift)).abs(), y_shift)
    } else {
        let shift = claimed.exponent.unsigned_abs();
        let extra = shift - y_shift;
        (
            ((d_num << extra) - BigInt::from(claimed.mantissa)).abs(),
            shift,
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct Boxes {
    pub(super) columns: Vec<(i64, i64)>,
    pub(super) built: Vec<(i64, i64)>,
    pub(super) rows: Vec<(i64, i64)>,
    pub(super) steering: Option<Steering>,
}

impl Boxes {
    pub(super) fn new(lp: &lp::ExtractedLp) -> Result<Boxes, checker::Failure> {
        let columns = lp.columns.clone();
        let rows = lp
            .rows
            .iter()
            .map(|r| Boxes::clip(&columns, r))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Boxes {
            built: columns.clone(),
            columns,
            rows,
            steering: None,
        })
    }

    pub(super) fn steered(
        lp: &lp::ExtractedLp,
        free: &[(bool, bool)],
    ) -> Result<Boxes, checker::Failure> {
        let columns = lp.columns.clone();
        let (steering, rows) = Steering::clip(&columns, free, &lp.rows)?;
        Ok(Boxes {
            built: columns.clone(),
            columns,
            rows,
            steering: Some(steering),
        })
    }

    pub(super) fn replaced(
        &self,
        columns: Vec<(i64, i64)>,
        rows: Vec<(i64, i64)>,
    ) -> Result<Boxes, checker::Failure> {
        if columns.len() != self.columns.len() || rows.len() != self.rows.len() {
            return Err(checker::Failure::Shape);
        }
        Ok(Boxes {
            columns,
            built: self.built.clone(),
            rows,
            steering: self.steering.clone(),
        })
    }

    pub(super) fn sides(&self, var: usize) -> (bool, bool) {
        let Some(st) = &self.steering else {
            return (false, false);
        };
        let (lo, hi) = st.sides(var);
        match (self.columns.get(var), self.built.get(var)) {
            (Some(&(cur_lo, cur_hi)), Some(&(b_lo, b_hi))) => {
                (lo && cur_lo == b_lo, hi && cur_hi == b_hi)
            }
            _ => (lo, hi),
        }
    }

    pub(super) fn written(&self, var: usize) -> (Option<i64>, Option<i64>) {
        self.steering
            .as_ref()
            .map_or((None, None), |st| st.written(var))
    }

    pub(super) fn proven(
        &self,
        y: &[BigRational],
        d: &[BigRational],
    ) -> Result<BigRational, checker::Failure> {
        if self.steering.is_some() {
            let n = self.columns.len();
            let picked = |var: usize, w: &BigRational| {
                let (lo, hi) = self.sides(var);
                (w.is_positive() && lo) || (w.is_negative() && hi)
            };
            if let Some(target) = y
                .iter()
                .enumerate()
                .find(|&(r, w)| picked(n + r, w))
                .map(|(r, _)| checker::Target::Row(r))
                .or_else(|| {
                    d.iter()
                        .enumerate()
                        .find(|&(c, w)| picked(c, w))
                        .map(|(c, _)| checker::Target::Column(c))
                })
            {
                return Err(checker::Failure::OnSteering { target });
            }
        }
        Ok(self.bound(y, d))
    }

    pub(super) fn proven_scaled(
        &self,
        y_int: &[BigInt],
        d_num: &[BigInt],
        common_den: &BigInt,
    ) -> Result<BigRational, checker::Failure> {
        if self.steering.is_some() {
            let n = self.columns.len();
            let picked = |var: usize, w: &BigInt| {
                let (lo, hi) = self.sides(var);
                (w.is_positive() && lo) || (w.is_negative() && hi)
            };
            if let Some(target) = y_int
                .iter()
                .enumerate()
                .find(|&(r, w)| picked(n + r, w))
                .map(|(r, _)| checker::Target::Row(r))
                .or_else(|| {
                    d_num
                        .iter()
                        .enumerate()
                        .find(|&(c, w)| picked(c, w))
                        .map(|(c, _)| checker::Target::Column(c))
                })
            {
                return Err(checker::Failure::OnSteering { target });
            }
        }
        Ok(self.bound_scaled(y_int, d_num, common_den))
    }

    fn bound_scaled(&self, y_int: &[BigInt], d_num: &[BigInt], common_den: &BigInt) -> BigRational {
        let acc = self.bound_sum_scaled(y_int, d_num);
        if acc.is_zero() {
            return BigRational::zero();
        }
        if common_den.is_one() {
            BigRational::from_integer(acc)
        } else if let Some(shift) = rational::Rational::power_of_two_shift(common_den) {
            rational::Dyadic::from_bigint_shifted(acc, shift)
        } else {
            BigRational::new(acc, common_den.clone())
        }
    }

    pub(super) fn bound_dyadic(
        &self,
        y_int: &[BigInt],
        d_num: &[BigInt],
        shift: u32,
    ) -> BigRational {
        rational::Dyadic::from_bigint_shifted(self.bound_sum_scaled(y_int, d_num), shift)
    }

    fn bound_sum_scaled(&self, y_int: &[BigInt], d_num: &[BigInt]) -> BigInt {
        let mut acc = BigInt::zero();
        let mut add = |val: &BigInt, &(lower, upper): &(i64, i64)| {
            if val.is_zero() {
                return;
            }
            let (lo, hi) = (lower.min(upper), lower.max(upper));
            let picked = if val.is_positive() { lo } else { hi };
            match picked {
                0 => {}
                1 => acc += val,
                -1 => acc -= val,
                _ => acc += val * i128::from(picked),
            }
        };
        for (y_val, range) in y_int.iter().zip(&self.rows) {
            add(y_val, range);
        }
        for (d_val, bounds) in d_num.iter().zip(&self.columns) {
            add(d_val, bounds);
        }

        acc
    }

    pub(super) fn bound(&self, y: &[BigRational], d: &[BigRational]) -> BigRational {
        let common_den = rational::Rational::common_denom(y.iter().chain(d.iter()));
        let mut acc = BigInt::zero();
        let mut add = |val: &BigRational, &(lower, upper): &(i64, i64)| {
            if val.is_zero() {
                return;
            }
            let (lo, hi) = (lower.min(upper), lower.max(upper));
            let picked = if val.is_positive() { lo } else { hi };
            acc += rational::Rational::scale_to(val, &common_den) * i128::from(picked);
        };
        for (y_val, range) in y.iter().zip(&self.rows) {
            add(y_val, range);
        }
        for (d_val, bounds) in d.iter().zip(&self.columns) {
            add(d_val, bounds);
        }
        if acc.is_zero() {
            BigRational::zero()
        } else if common_den.is_one() {
            BigRational::from_integer(acc)
        } else {
            BigRational::new(acc, common_den)
        }
    }

    fn clip(
        columns: &[(i64, i64)],
        row: &lp::ExtractedRow,
    ) -> Result<(i64, i64), checker::Failure> {
        let (act_lo, act_hi) = row
            .terms
            .iter()
            .try_fold((0_i128, 0_i128), |(lo, hi), term| {
                let &(c_lo, c_hi) = columns.get(term.column as usize)?;
                let at_lo = i128::from(term.value) * i128::from(c_lo);
                let at_hi = i128::from(term.value) * i128::from(c_hi);
                Some((
                    lo.checked_add(at_lo.min(at_hi))?,
                    hi.checked_add(at_lo.max(at_hi))?,
                ))
            })
            .ok_or(checker::Failure::Shape)?;
        let (lo, hi) = match row.range {
            domain::Range::Equal(v) => (i128::from(v), i128::from(v)),
            domain::Range::AtLeast(v) => (i128::from(v), act_hi),
            domain::Range::AtMost(v) => (act_lo, i128::from(v)),
            domain::Range::Between(b) => (i128::from(b.lower()), i128::from(b.upper())),
        };
        let lower = i64::try_from(lo.max(act_lo)).map_err(|_| checker::Failure::Shape)?;
        let upper = i64::try_from(hi.min(act_hi)).map_err(|_| checker::Failure::Shape)?;
        Ok((lower, upper))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Steering {
    sides: Vec<(bool, bool)>,
    written: Vec<(Option<i64>, Option<i64>)>,
}

impl Steering {
    const LIMIT: i128 = 1 << 53;

    fn clip(
        columns: &[(i64, i64)],
        free: &[(bool, bool)],
        rows: &[lp::ExtractedRow],
    ) -> Result<(Steering, Vec<(i64, i64)>), checker::Failure> {
        if free.len() != columns.len() {
            return Err(checker::Failure::Shape);
        }
        let mut sides = free.to_vec();
        let mut written = vec![(None, None); free.len()];
        let mut boxes = Vec::with_capacity(rows.len());
        for row in rows {
            let row_clip = Steering::clip_row(columns, free, row)?;
            sides.push(row_clip.sides);
            written.push(row_clip.written);
            boxes.push(row_clip.bounds);
        }
        Ok((Steering { sides, written }, boxes))
    }

    pub(super) fn sides(&self, var: usize) -> (bool, bool) {
        self.sides.get(var).copied().unwrap_or((false, false))
    }

    pub(super) fn written(&self, var: usize) -> (Option<i64>, Option<i64>) {
        self.written.get(var).copied().unwrap_or((None, None))
    }

    fn clip_row(
        columns: &[(i64, i64)],
        free: &[(bool, bool)],
        row: &lp::ExtractedRow,
    ) -> Result<ClippedRow, checker::Failure> {
        let mut low = 0_i128;
        let mut high = 0_i128;
        let (mut st_lo, mut st_hi) = (false, false);
        for term in &row.terms {
            let col = term.column as usize;
            let &(c_lo, c_hi) = columns.get(col).ok_or(checker::Failure::Shape)?;
            let &(f_lo, f_hi) = free.get(col).ok_or(checker::Failure::Shape)?;
            let at_lo = i128::from(term.value) * i128::from(c_lo);
            let at_hi = i128::from(term.value) * i128::from(c_hi);
            low = low
                .checked_add(at_lo.min(at_hi))
                .ok_or(checker::Failure::Shape)?;
            high = high
                .checked_add(at_lo.max(at_hi))
                .ok_or(checker::Failure::Shape)?;
            let (to_lo, to_hi) = if term.value < 0 {
                (f_hi, f_lo)
            } else {
                (f_lo, f_hi)
            };
            st_lo |= to_lo;
            st_hi |= to_hi;
        }
        let (own_lo, own_hi) = row.range.bounds();
        let req_lo = own_lo.map_or(low, i128::from);
        let req_hi = own_hi.map_or(high, i128::from);
        let mut lower = req_lo.max(low);
        let mut upper = req_hi.min(high);
        if lower > upper && req_lo > high && st_hi {
            upper = lower;
        } else if lower > upper && req_hi < low && st_lo {
            lower = upper;
        }
        let steering = (
            st_lo && own_lo.is_none_or(|own| i128::from(own) < low),
            st_hi && own_hi.is_none_or(|own| i128::from(own) > high),
        );
        let sat = |side: i128, steer: SideSteer| {
            let clamped = match steer {
                SideSteer::Steering => side.clamp(-Steering::LIMIT, Steering::LIMIT),
                SideSteer::Owned => side,
            };
            i64::try_from(clamped).map_err(|_| checker::Failure::Shape)
        };
        let lo_steer = if steering.0 {
            SideSteer::Steering
        } else {
            SideSteer::Owned
        };
        let hi_steer = if steering.1 {
            SideSteer::Steering
        } else {
            SideSteer::Owned
        };
        let written = (own_lo.filter(|_| steering.0), own_hi.filter(|_| steering.1));
        Ok(ClippedRow {
            sides: steering,
            written,
            bounds: (sat(lower, lo_steer)?, sat(upper, hi_steer)?),
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct Scale {
    pub(super) columns: Vec<i32>,
    pub(super) rows: Vec<i32>,
    pub(super) primal_rows: Vec<i32>,
    pub(super) objective: i32,
}

impl Scale {
    const OBJECTIVE_EXPONENT: i32 = 10;
    const WIDE_BOX: u64 = 1 << 10;
    const SCALED_BITS: i32 = 4;
    const COLUMN_LIMIT: i32 = 32;
    const CHECKED_BOX_EXPONENT: u32 = 14;
    const WIDE_BOX_EXPONENT: u32 = 46;
    const WIDE_COLUMN_LIMIT: i32 = 16;
    const PRIMAL_COLUMN_LIMIT: i32 = 10;

    pub(super) fn new(lp: &lp::ExtractedLp, free: &[(bool, bool)]) -> Scale {
        let largest = |&(lo, hi): &(i64, i64)| lo.unsigned_abs().max(hi.unsigned_abs());
        let has_free = free.iter().any(|&(lo, hi)| lo || hi);
        let reaches = |exp: u32| lp.columns.iter().any(|c| largest(c) >= (1_u64 << exp));
        let limit = if (has_free && reaches(Self::CHECKED_BOX_EXPONENT))
            || reaches(Self::WIDE_BOX_EXPONENT)
        {
            Self::WIDE_COLUMN_LIMIT
        } else {
            Self::COLUMN_LIMIT
        };
        let columns: Vec<i32> = lp
            .columns
            .iter()
            .map(|c| Self::column(largest(c), limit))
            .collect();
        let col_shift =
            |t: &lp::ExtractedTerm| columns.get(t.column as usize).copied().unwrap_or(0);
        let rows: Vec<i32> = lp
            .rows
            .iter()
            .map(|r| {
                Self::row(
                    r.terms
                        .iter()
                        .filter(|t| t.value != 0)
                        .map(|t| Self::floor_log2(t.value.unsigned_abs()) + col_shift(t)),
                )
            })
            .collect();
        let primal_rows: Vec<i32> = lp
            .rows
            .iter()
            .map(|r| {
                Self::row(
                    r.terms
                        .iter()
                        .filter(|t| t.value != 0)
                        .map(|t| Self::floor_log2(t.value.unsigned_abs())),
                )
            })
            .zip(&rows)
            .map(|(raw, &scaled)| scaled.min(raw + Self::PRIMAL_COLUMN_LIMIT))
            .collect();
        let max_cost = lp
            .objective_terms
            .iter()
            .filter(|t| t.value != 0)
            .map(|t| Self::ceil_log2(t.value.unsigned_abs()) + col_shift(t))
            .max()
            .unwrap_or(0);
        Scale {
            columns,
            rows,
            primal_rows,
            objective: (max_cost - Self::OBJECTIVE_EXPONENT).max(0),
        }
    }

    pub(super) fn primal_column(col: i32) -> i32 {
        col.min(Self::PRIMAL_COLUMN_LIMIT)
    }

    fn column(largest: u64, limit: i32) -> i32 {
        if largest <= Self::WIDE_BOX {
            return 0;
        }
        (Self::floor_log2(largest) + 1 - Self::SCALED_BITS).clamp(0, limit)
    }

    fn row(magnitudes: impl Iterator<Item = i32>) -> i32 {
        let range = magnitudes.fold(None, |r: Option<(i32, i32)>, m| {
            Some(r.map_or((m, m), |(lo, hi)| (lo.min(m), hi.max(m))))
        });
        range.map_or(0, |(lo, hi)| (lo + hi + 1).div_euclid(2))
    }

    fn floor_log2(v: u64) -> i32 {
        63 - i32::try_from(v.leading_zeros()).unwrap_or(63)
    }

    fn ceil_log2(v: u64) -> i32 {
        if v <= 1 {
            0
        } else {
            Self::floor_log2(v - 1) + 1
        }
    }
}

pub(super) enum Violation {
    Primal(BigRational),
    Position(BigRational),
    Dual(BigRational),
}

impl Violation {
    pub(super) fn at(self, target: checker::Target) -> checker::Failure {
        match self {
            Violation::Primal(by) => checker::Failure::Primal {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
            Violation::Position(by) => checker::Failure::Position {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
            Violation::Dual(by) => checker::Failure::Dual {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
        }
    }
}

pub(super) fn measure_rational(
    value: &BigRational,
    d: &BigRational,
    status: checker::Status,
    (lower, upper): (i64, i64),
    (primal_tol, dual_tol): (&BigRational, &BigRational),
) -> Result<BigRational, Violation> {
    let lo = rational::Rational::integer(lower);
    let hi = rational::Rational::integer(upper);
    let outside = if *value < lo {
        &lo - value
    } else if *value > hi {
        value - &hi
    } else {
        BigRational::zero()
    };
    if outside > *primal_tol {
        return Err(Violation::Primal(outside));
    }
    let fixed = lo == hi;
    let (position, dual_viol) = match status {
        checker::Status::Basic => (BigRational::zero(), d.abs()),
        checker::Status::Lower => ((value - &lo).abs(), (-d).max(BigRational::zero())),
        checker::Status::Upper => ((value - &hi).abs(), d.clone().max(BigRational::zero())),
    };
    if position > *primal_tol {
        return Err(Violation::Position(position));
    }
    let dual_viol = if fixed {
        BigRational::zero()
    } else {
        dual_viol
    };
    if dual_viol > *dual_tol {
        return Err(Violation::Dual(dual_viol));
    }
    Ok(dual_viol * (hi - lo) + d.abs() * (outside + position))
}

pub(super) fn measure_column_dyadic(
    value: rational::Dyadic,
    (d_num, d_shift): (&BigInt, u32),
    status: checker::Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let (outside, position, val_shift) = if value.mantissa == 0 {
        let out_i = if 0 < lower {
            i128::from(lower)
        } else if 0 > upper {
            -i128::from(upper)
        } else {
            0
        };
        let pos_i = match status {
            checker::Status::Basic => 0,
            checker::Status::Lower => i128::from(lower).abs(),
            checker::Status::Upper => i128::from(upper).abs(),
        };
        if out_i == 0 && pos_i == 0 {
            return finish_dual_only(
                (d_num, d_shift),
                status,
                (lower, upper),
                dual_exp,
                tol_factor,
            );
        }
        (BigInt::from(out_i), BigInt::from(pos_i), 0_u32)
    } else {
        let (diff_lo, val_shift) = value.sub_i64(lower);
        let (diff_hi, _) = if lower == upper {
            (diff_lo.clone(), val_shift)
        } else {
            value.sub_i64(upper)
        };
        let outside = if diff_lo.is_negative() {
            -diff_lo.clone()
        } else if diff_hi.is_positive() {
            diff_hi.clone()
        } else {
            BigInt::zero()
        };
        let position = match status {
            checker::Status::Basic => BigInt::zero(),
            checker::Status::Lower => diff_lo.abs(),
            checker::Status::Upper => diff_hi.abs(),
        };
        (outside, position, val_shift)
    };

    finish_dyadic(
        PrimalSlacks {
            outside,
            position,
            val_shift,
        },
        (d_num, d_shift),
        status,
        (lower, upper),
        (primal_exp, dual_exp),
        tol_factor,
    )
}

pub(super) fn measure_scaled_dyadic(
    (val_num, val_shift): (&BigInt, u32),
    (d_num, d_shift): (&BigInt, u32),
    status: checker::Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let lo_s = if lower == 0 {
        BigInt::zero()
    } else if val_shift == 0 {
        BigInt::from(lower)
    } else {
        BigInt::from(lower) << val_shift
    };
    let hi_s = if upper == lower {
        lo_s.clone()
    } else if upper == 0 {
        BigInt::zero()
    } else if val_shift == 0 {
        BigInt::from(upper)
    } else {
        BigInt::from(upper) << val_shift
    };
    let outside = if *val_num < lo_s {
        &lo_s - val_num
    } else if *val_num > hi_s {
        val_num - &hi_s
    } else {
        BigInt::zero()
    };
    let position = match status {
        checker::Status::Basic => BigInt::zero(),
        checker::Status::Lower => (val_num - &lo_s).abs(),
        checker::Status::Upper => (val_num - &hi_s).abs(),
    };
    finish_dyadic(
        PrimalSlacks {
            outside,
            position,
            val_shift,
        },
        (d_num, d_shift),
        status,
        (lower, upper),
        (primal_exp, dual_exp),
        tol_factor,
    )
}

fn finish_dual_only(
    (d_num, d_shift): (&BigInt, u32),
    status: checker::Status,
    (lower, upper): (i64, i64),
    dual_exp: i32,
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let fixity = if lower == upper {
        ColumnFixity::Fixed
    } else {
        ColumnFixity::Free
    };
    let Some(dv) = dual_violation(d_num, status, fixity) else {
        return Ok(None);
    };
    if rational::Dyadic::exceeds_scaled_unit(&dv, d_shift, tol_factor, dual_exp) {
        return Err(Violation::Dual(rational::Dyadic::from_bigint_shifted(
            dv, d_shift,
        )));
    }
    let width = i128::from(upper) - i128::from(lower);
    Ok(Some(rational::Dyadic::from_bigint_shifted(
        dv * width,
        d_shift,
    )))
}

fn finish_dyadic(
    slacks: PrimalSlacks,
    (d_num, d_shift): (&BigInt, u32),
    status: checker::Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let PrimalSlacks {
        outside,
        position,
        val_shift,
    } = slacks;
    if !outside.is_zero()
        && rational::Dyadic::exceeds_scaled_unit(&outside, val_shift, tol_factor, primal_exp)
    {
        return Err(Violation::Primal(rational::Dyadic::from_bigint_shifted(
            outside, val_shift,
        )));
    }
    if !position.is_zero()
        && rational::Dyadic::exceeds_scaled_unit(&position, val_shift, tol_factor, primal_exp)
    {
        return Err(Violation::Position(rational::Dyadic::from_bigint_shifted(
            position, val_shift,
        )));
    }
    let fixity = if lower == upper {
        ColumnFixity::Fixed
    } else {
        ColumnFixity::Free
    };
    let dv = dual_violation(d_num, status, fixity);
    if let Some(d_v) = &dv
        && rational::Dyadic::exceeds_scaled_unit(d_v, d_shift, tol_factor, dual_exp)
    {
        return Err(Violation::Dual(rational::Dyadic::from_bigint_shifted(
            d_v.clone(),
            d_shift,
        )));
    }
    let has_primal = !outside.is_zero() || !position.is_zero();
    if dv.is_none() && (!has_primal || d_num.is_zero()) {
        return Ok(None);
    }
    let mut share = BigRational::zero();
    if let Some(d_v) = dv {
        let width = i128::from(upper) - i128::from(lower);
        share += rational::Dyadic::from_bigint_shifted(d_v * width, d_shift);
    }
    if has_primal && !d_num.is_zero() {
        let primal_sum = outside + position;
        share += rational::Dyadic::from_bigint_shifted(
            d_num.abs() * primal_sum,
            d_shift.saturating_add(val_shift),
        );
    }

    Ok(Some(share))
}

pub(super) fn dual_violation(
    d_num: &BigInt,
    status: checker::Status,
    fixity: ColumnFixity,
) -> Option<BigInt> {
    if fixity == ColumnFixity::Fixed || d_num.is_zero() {
        return None;
    }
    match status {
        checker::Status::Basic => Some(d_num.abs()),
        checker::Status::Lower => d_num.is_negative().then(|| -d_num),
        checker::Status::Upper => d_num.is_positive().then(|| d_num.clone()),
    }
}
