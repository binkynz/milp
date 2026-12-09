//! Exact rational basis evaluation entrypoints, recession-ray verification, and helpers.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{domain, raw};
use milp_exact::{linear, number, rational};
use milp_simplex::engine::basis as simplex_basis;
use milp_simplex::model::{column as simplex_column, row as simplex_row};
use milp_simplex::solve::{ray as simplex_ray, solution as simplex_solution};

use crate::solver::verify_basis;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideFreedom {
    Bounded,
    Free,
}

impl SideFreedom {
    pub(crate) const fn from_free(is_free: bool) -> Self {
        if is_free { Self::Free } else { Self::Bounded }
    }

    pub(crate) const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ActiveCol {
    pub(crate) id: simplex_column::Id,
    pub(crate) lower: i64,
    pub(crate) upper: i64,
    pub(crate) free_lower: SideFreedom,
    pub(crate) free_upper: SideFreedom,
}

#[derive(Clone, Copy)]
pub(crate) struct RowView<'a> {
    pub(crate) id: simplex_row::Id,
    pub(crate) terms: &'a [(u32, i64)],
    pub(crate) range: simplex_row::Range,
    pub(crate) box_lower: i64,
    pub(crate) box_upper: i64,
    pub(crate) free_lower: SideFreedom,
    pub(crate) free_upper: SideFreedom,
}

pub(crate) fn make_row_view<'a>(
    id: simplex_row::Id,
    terms: &'a [(u32, i64)],
    range: simplex_row::Range,
    cols: &[ActiveCol],
) -> Option<RowView<'a>> {
    let mut low = 0_i128;
    let mut high = 0_i128;
    let (mut st_lo, mut st_hi) = (false, false);
    for &(slot, coeff) in terms {
        let col = usize::try_from(slot).ok().and_then(|i| cols.get(i))?;
        let at_lo = i128::from(coeff).checked_mul(i128::from(col.lower))?;
        let at_hi = i128::from(coeff).checked_mul(i128::from(col.upper))?;
        low = low.checked_add(at_lo.min(at_hi))?;
        high = high.checked_add(at_lo.max(at_hi))?;
        let (to_lo, to_hi) = if coeff < 0 {
            (col.free_upper.is_free(), col.free_lower.is_free())
        } else {
            (col.free_lower.is_free(), col.free_upper.is_free())
        };
        st_lo |= to_lo;
        st_hi |= to_hi;
    }
    let (own_lo, own_hi) = match range {
        simplex_row::Range::Equal(v) => (Some(v), Some(v)),
        simplex_row::Range::AtLeast(v) => (Some(v), None),
        simplex_row::Range::AtMost(v) => (None, Some(v)),
        simplex_row::Range::Between(b) => (Some(b.lower()), Some(b.upper())),
    };
    let req_lo = own_lo.map_or(low, i128::from);
    let req_hi = own_hi.map_or(high, i128::from);
    let mut lower = req_lo.max(low);
    let mut upper = req_hi.min(high);
    if lower > upper && req_lo > high && st_hi {
        upper = lower;
    } else if lower > upper && req_hi < low && st_lo {
        lower = upper;
    }
    let free_lower =
        SideFreedom::from_free(st_lo && own_lo.is_none_or(|own| i128::from(own) < low));
    let free_upper =
        SideFreedom::from_free(st_hi && own_hi.is_none_or(|own| i128::from(own) > high));
    let limit = i128::from(domain::BOUND_LIMIT);
    let sat = |side: i128, freedom: SideFreedom| -> Option<i64> {
        let clamped = match freedom {
            SideFreedom::Free => side.clamp(-limit, limit),
            SideFreedom::Bounded => side,
        };
        i64::try_from(clamped).ok()
    };

    Some(RowView {
        id,
        terms,
        range,
        box_lower: sat(lower, free_lower)?,
        box_upper: sat(upper, free_upper)?,
        free_lower,
        free_upper,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NeedDuals {
    Yes,
    No,
    ScaledOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SteeringMode {
    ExactOnly,
    AllowSteered,
}

pub(crate) struct ScaledDualParts {
    pub(crate) primal_nums: Vec<BigInt>,
    pub(crate) objective_min_num: BigInt,
    pub(crate) common_den: BigInt,
}

pub(crate) struct VerifiedOptimal {
    pub(crate) objective_min: number::Rational,
    pub(crate) primals: Vec<number::Rational>,
    pub(crate) duals_min: Vec<number::Rational>,
    pub(crate) reduced_costs_min: Vec<number::Rational>,
    pub(crate) scaled_parts: Option<ScaledDualParts>,
}

pub(crate) enum PrimalCheck {
    Exact {
        objective_min: number::Rational,
        primals: Vec<number::Rational>,
    },
    Scaled {
        primal_nums: Vec<BigInt>,
        objective_min_num: BigInt,
        common_den: BigInt,
    },
}

pub(crate) enum BasisCheck {
    Optimal(Box<VerifiedOptimal>),
    UnboundedRay {
        ray: Vec<(u32, i128)>,
        primals: Option<Vec<number::Rational>>,
    },
    InvalidBasis,
}

pub(crate) struct VerifyProblem<'a> {
    pub(crate) cols: &'a [ActiveCol],
    pub(crate) rows: &'a [RowView<'a>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) offset_min: i128,
}

pub(crate) struct BasisStatuses<'a> {
    pub(crate) col_statuses: &'a [simplex_basis::Status],
    pub(crate) row_statuses: &'a [simplex_basis::Status],
    pub(crate) col_to_basic: &'a [u32],
    pub(crate) nonbasic_rows: &'a [u32],
}

pub(crate) struct EvalContext<'a> {
    pub(crate) problem: VerifyProblem<'a>,
    pub(crate) basis: BasisStatuses<'a>,
    pub(crate) need_duals: NeedDuals,
}

pub(crate) fn evaluate_basis(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
    offset_min: i128,
    need_duals: NeedDuals,
    cancel: Option<&AtomicBool>,
) -> BasisCheck {
    if cols
        .iter()
        .any(|c| c.free_lower.is_free() || c.free_upper.is_free())
    {
        for (cand_col, _) in view.ray_candidates() {
            if let Some(edge) = view.ray(cand_col)
                && let Some(check) = try_ray_edge(view, &edge, cols, rows, costs_min, cancel)
            {
                return check;
            }
        }
        for (cand_row, _) in view.row_ray_candidates() {
            if let Some(edge) = view.row_ray(cand_row)
                && let Some(check) = try_ray_edge(view, &edge, cols, rows, costs_min, cancel)
            {
                return check;
            }
        }
    }

    verify_basis::reconstruct_basis_exact(
        view, cols, rows, costs_min, offset_min, need_duals, cancel,
    )
}

fn try_ray_edge(
    view: &simplex_solution::View<'_>,
    edge: &simplex_ray::Ray,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
    cancel: Option<&AtomicBool>,
) -> Option<BasisCheck> {
    let entries: Vec<(u32, i128)> = edge
        .entries()
        .iter()
        .map(|&(id, val)| (id.get(), val))
        .collect();
    if !verify_recession_ray(&entries, cols, rows, costs_min) {
        return None;
    }

    let primals = reconstruct_primals(view, cols, rows, SteeringMode::AllowSteered, cancel)
        .map(|vals| vals.into_iter().map(number::Rational::from_big).collect());
    Some(BasisCheck::UnboundedRay {
        ray: entries,
        primals,
    })
}

pub(crate) fn verify_recession_ray(
    entries: &[(u32, i128)],
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
) -> bool {
    if entries.is_empty() {
        return false;
    }
    let mut ray_map: BTreeMap<u32, BigInt> = BTreeMap::new();
    let mut obj_slope = BigInt::zero();
    for &(slot, val) in entries {
        let Some(col) = usize::try_from(slot).ok().and_then(|i| cols.get(i)) else {
            return false;
        };
        if (val > 0 && !col.free_upper.is_free()) || (val < 0 && !col.free_lower.is_free()) {
            return false;
        }
        let cost = usize::try_from(slot)
            .ok()
            .and_then(|i| costs_min.get(i).copied())
            .unwrap_or(0);
        obj_slope += BigInt::from(cost) * BigInt::from(val);
        ray_map.insert(slot, BigInt::from(val));
    }
    if !obj_slope.is_negative() {
        return false;
    }

    for row in rows {
        let mut act = BigInt::zero();
        for &(slot, coeff) in row.terms {
            if let Some(d) = ray_map.get(&slot) {
                act += d * BigInt::from(coeff);
            }
        }
        let ok = match row.range {
            simplex_row::Range::Equal(_) | simplex_row::Range::Between(_) => act.is_zero(),
            simplex_row::Range::AtLeast(_) => !act.is_negative(),
            simplex_row::Range::AtMost(_) => !act.is_positive(),
        };
        if !ok {
            return false;
        }
    }

    true
}

pub(crate) fn reconstruct_primals(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    steering: SteeringMode,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<BigRational>> {
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(cols.len());
    let mut col_dense: Vec<Option<u32>> = vec![None; cols.len()];
    let mut unknowns = 0_usize;
    for (idx, col) in cols.iter().enumerate() {
        let status = view.status(col.id)?;
        let assigned = match status {
            simplex_basis::Status::Basic => None,
            _ => Some(assign_nonbasic_i64(col, status, steering)?),
        };
        if assigned.is_none() {
            let dense_u32 = u32::try_from(unknowns).ok()?;
            *col_dense.get_mut(idx)? = Some(dense_u32);
            unknowns += 1;
        }
        fixed.push(assigned);
    }

    let mut int_rows: Vec<Vec<(u32, i64)>> = Vec::new();
    let mut rhs_big: Vec<BigInt> = Vec::new();
    for row in rows {
        let status = view.row_status(row.id)?;
        if status == simplex_basis::Status::Basic {
            continue;
        }
        let side = nonbasic_row_side(row, status)?;
        let mut rhs = BigInt::from(side);
        let mut terms: Vec<(u32, i64)> = Vec::new();
        for &(slot, coeff) in row.terms {
            let slot_idx = usize::try_from(slot).ok()?;
            match fixed.get(slot_idx).copied().flatten() {
                Some(val) => rhs -= BigInt::from(coeff) * BigInt::from(val),
                None => terms.push((col_dense.get(slot_idx).copied().flatten()?, coeff)),
            }
        }
        int_rows.push(terms);
        rhs_big.push(rhs);
    }

    let solved_unknowns: Vec<BigRational> = if unknowns == 0 && int_rows.is_empty() {
        Vec::new()
    } else if unknowns == int_rows.len() && unknowns > 0 {
        let res = linear::solve_i64_scaled(
            unknowns,
            &int_rows,
            &rhs_big,
            linear::Limit::Unlimited,
            cancel,
        )?;
        let (mut nums, mut den) = res.solution;
        normalize_positive_den(&mut nums, &mut den);
        nums.into_iter()
            .map(|num| BigRational::new(num, den.clone()))
            .collect()
    } else {
        let equations: Vec<(BTreeMap<usize, BigRational>, BigRational)> = int_rows
            .into_iter()
            .zip(rhs_big)
            .map(|(row, rhs)| {
                let mut terms = BTreeMap::new();
                for (dense, coeff) in row {
                    if let Ok(d) = usize::try_from(dense) {
                        terms.insert(d, BigRational::from_integer(BigInt::from(coeff)));
                    }
                }
                (terms, BigRational::from_integer(rhs))
            })
            .collect();
        let solved = linear::solve_rational(equations, linear::Limit::Unlimited, cancel)?.solution;
        (0..unknowns)
            .map(|d| solved.get(&d).cloned())
            .collect::<Option<Vec<_>>>()?
    };

    let mut primals = Vec::with_capacity(cols.len());
    for (maybe_val, dense) in fixed.into_iter().zip(col_dense) {
        let val = match maybe_val {
            Some(v) => BigRational::from_integer(BigInt::from(v)),
            None => solved_unknowns.get(usize::try_from(dense?).ok()?)?.clone(),
        };
        primals.push(val);
    }

    let rat_i64 = |v: i64| BigRational::from_integer(BigInt::from(v));
    for (col, val) in cols.iter().zip(&primals) {
        if (!col.free_lower.is_free() && *val < rat_i64(col.lower))
            || (!col.free_upper.is_free() && *val > rat_i64(col.upper))
        {
            return None;
        }
    }
    for row in rows {
        let mut act = BigRational::zero();
        for &(slot, coeff) in row.terms {
            let v = primals.get(usize::try_from(slot).ok()?)?;
            act += v * rat_i64(coeff);
        }
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act == rat_i64(v),
            simplex_row::Range::AtLeast(v) => act >= rat_i64(v),
            simplex_row::Range::AtMost(v) => act <= rat_i64(v),
            simplex_row::Range::Between(b) => {
                act >= rat_i64(b.lower()) && act <= rat_i64(b.upper())
            }
        };
        if !ok {
            return None;
        }
    }

    Some(primals)
}

pub(crate) fn collect_nonbasic_vals(
    cols: &[ActiveCol],
    col_statuses: &[simplex_basis::Status],
    steering: SteeringMode,
) -> Option<Vec<i64>> {
    cols.iter()
        .zip(col_statuses)
        .map(|(col, &status)| assign_nonbasic_i64(col, status, steering))
        .collect()
}

pub(crate) fn assign_nonbasic_i64(
    col: &ActiveCol,
    status: simplex_basis::Status,
    steering: SteeringMode,
) -> Option<i64> {
    let allow_steering = steering == SteeringMode::AllowSteered;
    match status {
        simplex_basis::Status::Basic => Some(0),
        simplex_basis::Status::Lower => {
            if col.free_lower.is_free() && !allow_steering {
                col.free_upper.is_free().then_some(0)
            } else {
                Some(col.lower)
            }
        }
        simplex_basis::Status::Upper => {
            if col.free_upper.is_free() && !allow_steering {
                col.free_lower.is_free().then_some(0)
            } else {
                Some(col.upper)
            }
        }
    }
}

pub(crate) fn nonbasic_row_side(row: &RowView<'_>, status: simplex_basis::Status) -> Option<i64> {
    match status {
        simplex_basis::Status::Basic => None,
        simplex_basis::Status::Lower => Some(row.box_lower),
        simplex_basis::Status::Upper => Some(row.box_upper),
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
        number::Rational::from_big(BigRational::new(BigInt::from(num), BigInt::from(den)))
    })
}

pub(crate) fn rational_from_big_pair(num: &BigInt, den: &BigInt) -> number::Rational {
    if num.is_zero() {
        return number::Rational::zero();
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts(num.clone(), den.clone())
        .unwrap_or_else(|_| number::Rational::from_big(BigRational::new(num.clone(), den.clone())))
}

pub(crate) fn orient_rational(val: number::Rational, sense: raw::RawSense) -> number::Rational {
    match sense {
        raw::RawSense::Minimize => val,
        raw::RawSense::Maximize => val.negated(),
    }
}

pub(crate) fn rational_to_scaled_parts(
    values: &[number::Rational],
    extra: &number::Rational,
) -> (Vec<BigInt>, BigInt, BigInt) {
    let rats: Vec<BigRational> = values
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let extra_big = extra.to_big_rational();
    let common_den =
        rational::Rational::common_denom(rats.iter().chain(std::iter::once(&extra_big)));
    let nums = rats
        .iter()
        .map(|r| rational::Rational::scale_to(r, &common_den))
        .collect();
    let extra_num = rational::Rational::scale_to(&extra_big, &common_den);

    (nums, extra_num, common_den)
}
