//! Exact basis vertex solve (`B x_B = b`, `B^T y = c_B`) via Dixon p-adic expansion and
//! Markowitz elimination fallback.
//!
//! # References
//!
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.
//! - Harry M. Markowitz (1957), "The elimination form of the inverse and its application to
//!   linear programming", Management Science 3(3):255-269.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_exact::{dixon, rational};

use crate::checker::{self, lp, lp_system, lp_tolerances};

pub(super) struct Vertex<'c> {
    pub(super) rows: &'c [lp::ExtractedRow],
    pub(super) costs: &'c [BigRational],
    pub(super) boxes: &'c lp_tolerances::Boxes,
}

struct BasisLayout {
    n: usize,
    m: usize,
    statuses: Vec<checker::Status>,
    boxes: Vec<(i64, i64)>,
    unknown: Vec<Option<usize>>,
    basic: Vec<usize>,
}

#[derive(Clone, Copy)]
enum ReturnPrimals {
    No,
    Yes,
}

impl<'c> Vertex<'c> {
    pub(super) fn optimum(
        &self,
        claim: &checker::Claim,
    ) -> Result<Option<BigRational>, checker::Failure> {
        Ok(self
            .solve_optimum(claim, ReturnPrimals::No)?
            .map(|(obj, _, _)| obj))
    }

    pub(super) fn optimum_with_primals(
        &self,
        claim: &checker::Claim,
    ) -> Result<Option<(BigRational, Vec<BigRational>)>, checker::Failure> {
        Ok(self
            .solve_optimum(claim, ReturnPrimals::Yes)?
            .map(|(obj, nums, den)| {
                let primals = nums
                    .into_iter()
                    .map(|n| BigRational::new(n, den.clone()))
                    .collect();
                (obj, primals)
            }))
    }

    pub(super) fn optimum_scaled_with_primals(
        &self,
        claim: &checker::Claim,
    ) -> Result<Option<(BigInt, Vec<BigInt>, BigInt)>, checker::Failure> {
        let Some((obj, nums, den)) = self.solve_optimum(claim, ReturnPrimals::Yes)? else {
            return Ok(None);
        };
        if !obj.denom().is_one() && *obj.denom() != den {
            // Rational-cost fallback: rescale to a common denominator.
            let combined = obj.denom() * &den;
            let obj_num = obj.numer() * &den;
            let scaled_nums = nums.into_iter().map(|n| n * obj.denom()).collect();
            return Ok(Some((obj_num, scaled_nums, combined)));
        }
        let obj_num = if obj.denom().is_one() {
            obj.numer() * &den
        } else {
            obj.numer().clone()
        };
        Ok(Some((obj_num, nums, den)))
    }

    fn solve_optimum(
        &self,
        claim: &checker::Claim,
        return_primals: ReturnPrimals,
    ) -> Result<Option<(BigRational, Vec<BigInt>, BigInt)>, checker::Failure> {
        let layout = self.layout(claim)?;
        let (x_basic, y_scaled) = match self.solve_pair_fast(&layout)? {
            Some(pair) => pair,
            None => {
                let (primal, dual) = self.prepare_rational(&layout)?;
                let x_basic = primal.solve_scaled().ok_or(checker::Failure::Singular)?;
                let y_scaled = dual.solve_scaled().ok_or(checker::Failure::Singular)?;
                (x_basic, y_scaled)
            }
        };

        self.finish_optimum(&layout, x_basic, y_scaled, return_primals)
    }

    fn finish_optimum(
        &self,
        layout: &BasisLayout,
        (x_nums_basic, x_den): (Vec<BigInt>, BigInt),
        (y_nums, y_den): (Vec<BigInt>, BigInt),
        return_primals: ReturnPrimals,
    ) -> Result<Option<(BigRational, Vec<BigInt>, BigInt)>, checker::Failure> {
        let zero = BigInt::zero();
        let d_signs = self
            .reduced_signs_scaled(&y_nums, &y_den)
            .unwrap_or_else(|| {
                let y_rat = rational::Rational::to_rationals(&y_nums, &y_den);
                let mut d = self.costs.to_vec();
                for (row, y_i) in self.rows.iter().zip(&y_rat) {
                    for term in &row.terms {
                        if let Some(slot) = d.get_mut(term.column as usize) {
                            *slot -= y_i * rational::Rational::integer(term.value);
                        }
                    }
                }
                let zero_r = BigRational::zero();
                d.into_iter().map(|v| v.cmp(&zero_r)).collect()
            });
        let y_signs: Vec<Ordering> = y_nums.iter().map(|v| v.cmp(&zero)).collect();

        let in_force = self.boxes.steering.as_ref().map(|_| self.boxes);
        let (feasible, optimal) =
            Self::check_against_bounds(layout, &x_nums_basic, &x_den, &d_signs, &y_signs, in_force);
        if !feasible || !optimal {
            return Ok(None);
        }

        let build_primals = |x_den: &BigInt| -> Vec<BigInt> {
            if matches!(return_primals, ReturnPrimals::No) {
                return Vec::new();
            }
            (0..layout.n)
                .map(|var| match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => x_nums_basic.get(slot).cloned().unwrap_or_else(BigInt::zero),
                    None => Self::scaled_bound(
                        Self::nonbasic_value(var, &layout.statuses, &layout.boxes),
                        x_den,
                    ),
                })
                .collect()
        };

        if self.costs.iter().all(BigRational::is_integer) {
            let mut obj_num_i128 = 0_i128;
            let mut obj_num_big: Option<BigInt> = None;
            let x_den_i128 = x_den.to_i128();
            for (var, cost) in self.costs.iter().enumerate() {
                if cost.is_zero() {
                    continue;
                }
                let c_num = cost.numer();
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        let Some(x_num) = x_nums_basic.get(slot) else {
                            continue;
                        };
                        if x_num.is_zero() {
                            continue;
                        }
                        if obj_num_big.is_none()
                            && let Some(c_i) = c_num.to_i128()
                            && let Some(x_i) = x_num.to_i128()
                            && let Some(prod) = c_i.checked_mul(x_i)
                            && let Some(next) = obj_num_i128.checked_add(prod)
                        {
                            obj_num_i128 = next;
                        } else {
                            let acc = obj_num_big.get_or_insert_with(|| BigInt::from(obj_num_i128));
                            *acc += c_num * x_num;
                        }
                    }
                    None => {
                        let nb = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        if nb == 0 {
                            continue;
                        }
                        if obj_num_big.is_none()
                            && let (Some(c_i), Some(den_i)) = (c_num.to_i128(), x_den_i128)
                            && let Some(cn) = c_i.checked_mul(i128::from(nb))
                            && let Some(prod) = cn.checked_mul(den_i)
                            && let Some(next) = obj_num_i128.checked_add(prod)
                        {
                            obj_num_i128 = next;
                        } else {
                            let acc = obj_num_big.get_or_insert_with(|| BigInt::from(obj_num_i128));
                            *acc += c_num * Self::scaled_bound(nb, &x_den);
                        }
                    }
                }
            }
            let total_num = obj_num_big.unwrap_or_else(|| BigInt::from(obj_num_i128));
            let primals = build_primals(&x_den);
            return Ok(Some((
                BigRational::new(total_num, x_den.clone()),
                primals,
                x_den,
            )));
        }

        let mut objective = BigRational::zero();
        for (var, cost) in self.costs.iter().enumerate() {
            if cost.is_zero() {
                continue;
            }
            let x_var = match layout.unknown.get(var).copied().flatten() {
                Some(slot) => {
                    let num = x_nums_basic.get(slot).cloned().unwrap_or_else(BigInt::zero);
                    BigRational::new(num, x_den.clone())
                }
                None => BigRational::from_integer(BigInt::from(Self::nonbasic_value(
                    var,
                    &layout.statuses,
                    &layout.boxes,
                ))),
            };
            objective += cost * x_var;
        }
        let primals = build_primals(&x_den);
        Ok(Some((objective, primals, x_den)))
    }

    fn reduced_signs_scaled(&self, y_nums: &[BigInt], y_den: &BigInt) -> Option<Vec<Ordering>> {
        if !self.costs.iter().all(BigRational::is_integer) {
            return None;
        }
        if let Some(signs) = self.reduced_signs_i128(y_nums, y_den) {
            return Some(signs);
        }
        let mut d_num: Vec<BigInt> = if y_den.is_one() {
            self.costs.iter().map(|c| c.numer().clone()).collect()
        } else {
            self.costs.iter().map(|c| c.numer() * y_den).collect()
        };
        for (row, y_i) in self.rows.iter().zip(y_nums) {
            if y_i.is_zero() {
                continue;
            }
            for term in &row.terms {
                if let Some(slot) = d_num.get_mut(term.column as usize) {
                    match term.value {
                        0 => {}
                        1 => *slot -= y_i,
                        -1 => *slot += y_i,
                        val => *slot -= y_i * val,
                    }
                }
            }
        }
        let zero = BigInt::zero();
        Some(d_num.into_iter().map(|n| n.cmp(&zero)).collect())
    }

    fn reduced_signs_i128(&self, y_nums: &[BigInt], y_den: &BigInt) -> Option<Vec<Ordering>> {
        let den_i128 = y_den.to_i128()?;
        let y_i128: Vec<i128> = y_nums.iter().map(BigInt::to_i128).collect::<Option<_>>()?;
        let mut d_num = Vec::with_capacity(self.costs.len());
        for cost in self.costs {
            let c_i128 = cost.numer().to_i128()?;
            d_num.push(c_i128.checked_mul(den_i128)?);
        }
        for (row, &y_i) in self.rows.iter().zip(&y_i128) {
            if y_i == 0 {
                continue;
            }
            for term in &row.terms {
                let slot = d_num.get_mut(term.column as usize)?;
                let prod = y_i.checked_mul(i128::from(term.value))?;
                *slot = slot.checked_sub(prod)?;
            }
        }
        Some(d_num.into_iter().map(|v| v.cmp(&0_i128)).collect())
    }

    fn solve_pair_fast(
        &self,
        layout: &BasisLayout,
    ) -> Result<Option<dixon::ScaledPair>, checker::Failure> {
        if layout.m == 0 {
            let empty = (Vec::new(), BigInt::one());
            return Ok(Some((empty.clone(), empty)));
        }
        for r in 0..layout.m {
            let var = layout.n + r;
            if layout.unknown.get(var).copied().flatten().is_some()
                && self.costs.get(var).is_some_and(|c| !c.is_zero())
            {
                return self.solve_pair_fast_full(layout);
            }
        }

        let mut struct_slot = vec![None; layout.n];
        let mut dual_rhs = Vec::new();
        for (col, slot_out) in struct_slot.iter_mut().enumerate() {
            if layout.unknown.get(col).copied().flatten().is_some() {
                let Ok(idx) = u32::try_from(dual_rhs.len()) else {
                    return Ok(None);
                };
                match self.costs.get(col) {
                    None => {
                        *slot_out = Some(idx);
                        dual_rhs.push(BigInt::zero());
                    }
                    Some(val) if val.is_integer() => {
                        *slot_out = Some(idx);
                        dual_rhs.push(val.numer().clone());
                    }
                    Some(_) => return Ok(None),
                }
            }
        }

        let k = dual_rhs.len();
        let mut piv_rows = Vec::with_capacity(k);
        let mut primal_rows = Vec::with_capacity(k);
        let mut primal_rhs = Vec::with_capacity(k);
        let mut basic_logical_nb: Vec<Option<i128>> = vec![Some(0); layout.m];
        let mut basic_logical_nb_big: Vec<Option<BigInt>> = Vec::new();
        let mut scratch: Vec<(u32, i64)> = Vec::new();

        for (row_idx, constraint) in self.rows.iter().enumerate() {
            scratch.clear();
            let mut nb_small = 0_i128;
            let mut nb_big: Option<BigInt> = None;

            for term in &constraint.terms {
                let col = term.column as usize;
                let value = term.value;
                if value == 0 {
                    continue;
                }
                if let Some(s_idx) = struct_slot.get(col).copied().flatten() {
                    scratch.push((s_idx, value));
                } else {
                    let nonbasic = Self::nonbasic_value(col, &layout.statuses, &layout.boxes);
                    if nonbasic != 0 {
                        let prod = i128::from(value) * i128::from(nonbasic);
                        if let Some(big) = nb_big.as_mut() {
                            *big += prod;
                        } else if let Some(next) = nb_small.checked_add(prod) {
                            nb_small = next;
                        } else {
                            nb_big = Some(BigInt::from(nb_small) + prod);
                        }
                    }
                }
            }

            if layout
                .unknown
                .get(layout.n + row_idx)
                .copied()
                .flatten()
                .is_some()
            {
                if let Some(big) = nb_big {
                    if basic_logical_nb_big.is_empty() {
                        basic_logical_nb_big.resize(layout.m, None);
                    }
                    if let Some(slot) = basic_logical_nb_big.get_mut(row_idx) {
                        *slot = Some(big);
                    }
                } else if let Some(slot) = basic_logical_nb.get_mut(row_idx) {
                    *slot = Some(nb_small);
                }
                continue;
            }

            let Some(merged) = Self::merge_row_terms(&mut scratch) else {
                return Ok(None);
            };
            if merged.is_empty() {
                return Err(checker::Failure::Singular);
            }
            let s_nb = Self::nonbasic_value(layout.n + row_idx, &layout.statuses, &layout.boxes);
            let rhs = match nb_big {
                Some(big) => BigInt::from(s_nb) - big,
                None => match i128::from(s_nb).checked_sub(nb_small) {
                    Some(v) => BigInt::from(v),
                    None => BigInt::from(s_nb) - BigInt::from(nb_small),
                },
            };
            piv_rows.push(row_idx);
            primal_rows.push(merged);
            primal_rhs.push(rhs);
        }

        if piv_rows.len() != k {
            return Err(checker::Failure::Singular);
        }

        let (x_s_nums, x_den, y_p_nums, y_den) = if k == 0 {
            (Vec::new(), BigInt::one(), Vec::new(), BigInt::one())
        } else {
            let Some(((xn, xd), (yn, yd))) =
                dixon::solve_pair_i64_scaled(k, &primal_rows, &primal_rhs, &dual_rhs)
            else {
                return Ok(None);
            };
            (xn, xd, yn, yd)
        };

        let mut y_nums = vec![BigInt::zero(); layout.m];
        for (&row_idx, y_val) in piv_rows.iter().zip(y_p_nums) {
            if let Some(slot) = y_nums.get_mut(row_idx) {
                *slot = y_val;
            }
        }

        let mut x_nums_basic = vec![BigInt::zero(); layout.m];
        for (col, s_opt) in struct_slot.iter().enumerate() {
            if let Some(s_idx) = *s_opt
                && let Some(full_slot) = layout.unknown.get(col).copied().flatten()
                && let (Some(dst), Some(src)) = (
                    x_nums_basic.get_mut(full_slot),
                    x_s_nums.get(s_idx as usize),
                )
            {
                *dst = src.clone();
            }
        }

        let x_den_i128 = x_den.to_i128();
        let x_s_i128: Option<Vec<i128>> = if x_s_nums.is_empty() {
            Some(Vec::new())
        } else {
            x_s_nums.iter().map(BigInt::to_i128).collect()
        };

        for (row_idx, constraint) in self.rows.iter().enumerate() {
            let Some(full_slot) = layout.unknown.get(layout.n + row_idx).copied().flatten() else {
                continue;
            };
            let nb_big = basic_logical_nb_big.get(row_idx).and_then(|o| o.as_ref());
            let nb_small = basic_logical_nb
                .get(row_idx)
                .copied()
                .flatten()
                .unwrap_or(0);

            if nb_big.is_none()
                && let (Some(den_i), Some(xs_i)) = (x_den_i128, x_s_i128.as_deref())
                && let Some(init) = nb_small.checked_mul(den_i)
            {
                let mut acc = Some(init);
                for term in &constraint.terms {
                    let Some(s_idx) = struct_slot.get(term.column as usize).copied().flatten()
                    else {
                        continue;
                    };
                    let Some(&x_j) = xs_i.get(s_idx as usize) else {
                        acc = None;
                        break;
                    };
                    let Some(prod) = i128::from(term.value).checked_mul(x_j) else {
                        acc = None;
                        break;
                    };
                    let Some(next) = acc.and_then(|v| v.checked_add(prod)) else {
                        acc = None;
                        break;
                    };
                    acc = Some(next);
                }
                if let (Some(val), Some(dst)) = (acc, x_nums_basic.get_mut(full_slot)) {
                    *dst = BigInt::from(val);
                    continue;
                }
            }

            let mut val = match nb_big {
                Some(b) => b * &x_den,
                None if nb_small == 0 => BigInt::zero(),
                None => BigInt::from(nb_small) * &x_den,
            };
            for term in &constraint.terms {
                if term.value == 0 {
                    continue;
                }
                if let Some(s_idx) = struct_slot.get(term.column as usize).copied().flatten()
                    && let Some(x_j) = x_s_nums.get(s_idx as usize)
                    && !x_j.is_zero()
                {
                    val += x_j * term.value;
                }
            }
            if let Some(dst) = x_nums_basic.get_mut(full_slot) {
                *dst = val;
            }
        }

        Ok(Some(((x_nums_basic, x_den), (y_nums, y_den))))
    }

    fn merge_row_terms(scratch: &mut [(u32, i64)]) -> Option<Vec<(u32, i64)>> {
        scratch.sort_unstable_by_key(|&(col, _)| col);
        let mut merged: Vec<(u32, i64)> = Vec::with_capacity(scratch.len());
        for &(col, val) in scratch.iter() {
            if let Some((last_col, last_val)) = merged.last_mut()
                && *last_col == col
            {
                let sum = last_val.checked_add(val)?;
                if sum == 0 {
                    merged.pop();
                } else {
                    *last_val = sum;
                }
            } else {
                merged.push((col, val));
            }
        }
        Some(merged)
    }

    fn solve_pair_fast_full(
        &self,
        layout: &BasisLayout,
    ) -> Result<Option<dixon::ScaledPair>, checker::Failure> {
        let mut dual_rhs = Vec::with_capacity(layout.m);
        for &var in &layout.basic {
            match self.costs.get(var) {
                Some(val) if val.is_integer() => dual_rhs.push(val.numer().clone()),
                Some(_) => return Ok(None),
                None => dual_rhs.push(BigInt::zero()),
            }
        }

        let mut primal_rows = Vec::with_capacity(layout.m);
        let mut primal_rhs = Vec::with_capacity(layout.m);
        let mut scratch: Vec<(u32, i64)> = Vec::new();
        for (row_idx, constraint) in self.rows.iter().enumerate() {
            scratch.clear();
            let mut rhs_small = 0_i128;
            let mut rhs_big: Option<BigInt> = None;
            let logical = (layout.n + row_idx, -1_i64);
            let terms = constraint
                .terms
                .iter()
                .map(|t| (t.column as usize, t.value));

            for (var, value) in terms.chain([logical]) {
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        let Ok(slot_u32) = u32::try_from(slot) else {
                            return Ok(None);
                        };
                        if value != 0 {
                            scratch.push((slot_u32, value));
                        }
                    }
                    None => {
                        let nonbasic = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        if nonbasic == 0 || value == 0 {
                            continue;
                        }
                        let prod = i128::from(value) * i128::from(nonbasic);
                        if let Some(big) = rhs_big.as_mut() {
                            *big -= prod;
                        } else if let Some(next) = rhs_small.checked_sub(prod) {
                            rhs_small = next;
                        } else {
                            rhs_big = Some(BigInt::from(rhs_small) - prod);
                        }
                    }
                }
            }

            let Some(merged) = Self::merge_row_terms(&mut scratch) else {
                return Ok(None);
            };
            if merged.is_empty() {
                return Err(checker::Failure::Singular);
            }
            primal_rows.push(merged);
            primal_rhs.push(rhs_big.unwrap_or_else(|| BigInt::from(rhs_small)));
        }

        Ok(dixon::solve_pair_i64_scaled(
            layout.m,
            &primal_rows,
            &primal_rhs,
            &dual_rhs,
        ))
    }

    fn layout(&self, claim: &checker::Claim) -> Result<BasisLayout, checker::Failure> {
        let n = self.boxes.columns.len();
        let m = self.boxes.rows.len();
        if claim.basis.columns.len() != n || claim.basis.rows.len() != m {
            return Err(checker::Failure::Shape);
        }
        let statuses: Vec<checker::Status> = claim
            .basis
            .columns
            .iter()
            .chain(&claim.basis.rows)
            .copied()
            .collect();
        let boxes: Vec<(i64, i64)> = self
            .boxes
            .columns
            .iter()
            .chain(&self.boxes.rows)
            .copied()
            .collect();
        let mut unknown = vec![None; n + m];
        let mut basic = Vec::new();
        for (var, (status, slot)) in statuses.iter().zip(&mut unknown).enumerate() {
            if *status == checker::Status::Basic {
                *slot = Some(basic.len());
                basic.push(var);
            }
        }
        if basic.len() != m {
            return Err(checker::Failure::Basis);
        }

        Ok(BasisLayout {
            n,
            m,
            statuses,
            boxes,
            unknown,
            basic,
        })
    }

    fn prepare_rational(
        &self,
        layout: &BasisLayout,
    ) -> Result<(lp_system::RationalSystem, lp_system::RationalSystem), checker::Failure> {
        let mut primal = lp_system::RationalSystem::new(layout.m);
        let mut by_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); layout.n];
        for (row_idx, constraint) in self.rows.iter().enumerate() {
            let mut coeffs = BTreeMap::new();
            let mut rhs = BigRational::zero();
            let logical = (layout.n + row_idx, -1_i64);
            let terms = constraint
                .terms
                .iter()
                .map(|t| (t.column as usize, t.value));
            for (var, value) in terms.clone().chain([logical]) {
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        *coeffs.entry(slot).or_insert_with(BigRational::zero) +=
                            rational::Rational::integer(value);
                    }
                    None => {
                        let nb = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        rhs -= rational::Rational::integer(value) * rational::Rational::integer(nb);
                    }
                }
            }
            for (col, value) in terms {
                if let Some(entries) = by_col.get_mut(col) {
                    entries.push((row_idx, value));
                }
            }
            if !primal.add(coeffs, rhs) {
                return Err(checker::Failure::Singular);
            }
        }

        let mut dual = lp_system::RationalSystem::new(layout.m);
        for &var in &layout.basic {
            let col_entries: Vec<(usize, i64)> = match by_col.get(var) {
                Some(entries) => entries.clone(),
                None => vec![(var.saturating_sub(layout.n), -1)],
            };
            let coeffs: BTreeMap<usize, BigRational> = col_entries
                .into_iter()
                .map(|(r, v)| (r, rational::Rational::integer(v)))
                .collect();
            let cost = self
                .costs
                .get(var)
                .cloned()
                .unwrap_or_else(BigRational::zero);
            if !dual.add(coeffs, cost) {
                return Err(checker::Failure::Singular);
            }
        }

        Ok((primal, dual))
    }

    fn nonbasic_value(var: usize, statuses: &[checker::Status], boxes: &[(i64, i64)]) -> i64 {
        match (statuses.get(var), boxes.get(var)) {
            (Some(checker::Status::Upper), Some(&(_, upper))) => upper,
            (_, Some(&(lower, _))) => lower,
            (_, None) => 0,
        }
    }

    fn scaled_bound(bound: i64, den: &BigInt) -> BigInt {
        if bound == 0 {
            BigInt::zero()
        } else if den.is_one() {
            BigInt::from(bound)
        } else {
            BigInt::from(bound) * den
        }
    }

    fn rational_in_bounds(
        v: &BigInt,
        den: &BigInt,
        den_i128: Option<i128>,
        lower: Option<i64>,
        upper: Option<i64>,
    ) -> bool {
        if let (Some(vi), Some(di)) = (v.to_i128(), den_i128)
            && let (Some(s_lo), Some(s_hi)) = (
                lower.map_or(Some(None), |l| i128::from(l).checked_mul(di).map(Some)),
                upper.map_or(Some(None), |u| i128::from(u).checked_mul(di).map(Some)),
            )
        {
            return s_lo.is_none_or(|b| vi >= b) && s_hi.is_none_or(|b| vi <= b);
        }
        lower.is_none_or(|l| *v >= Self::scaled_bound(l, den))
            && upper.is_none_or(|u| *v <= Self::scaled_bound(u, den))
    }

    fn check_against_bounds(
        layout: &BasisLayout,
        x_nums: &[BigInt],
        den: &BigInt,
        d_signs: &[Ordering],
        y_signs: &[Ordering],
        in_force: Option<&lp_tolerances::Boxes>,
    ) -> (bool, bool) {
        let den_i128 = den.to_i128();
        let feasible = layout.boxes.iter().enumerate().all(|(var, &(lo, hi))| {
            let (lower, upper) = match in_force {
                Some(boxes) => {
                    let (free_lo, free_hi) = boxes.sides(var);
                    let (written_lo, written_hi) = boxes.written(var);
                    (
                        (!free_lo).then_some(lo).or(written_lo),
                        (!free_hi).then_some(hi).or(written_hi),
                    )
                }
                None => (Some(lo), Some(hi)),
            };
            match layout.unknown.get(var).copied().flatten() {
                Some(slot) => x_nums
                    .get(slot)
                    .is_some_and(|v| Self::rational_in_bounds(v, den, den_i128, lower, upper)),
                None => {
                    let v = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                    lower.is_none_or(|l| v >= l) && upper.is_none_or(|u| v <= u)
                }
            }
        });
        let optimal = d_signs
            .iter()
            .copied()
            .chain(y_signs.iter().copied())
            .zip(&layout.statuses)
            .zip(&layout.boxes)
            .enumerate()
            .all(|(var, ((sign, status), &(lo, hi)))| match status {
                checker::Status::Basic => true,
                checker::Status::Lower | checker::Status::Upper
                    if in_force.is_none() && lo == hi =>
                {
                    true
                }
                checker::Status::Lower if in_force.is_none() => sign != Ordering::Less,
                checker::Status::Upper if in_force.is_none() => sign != Ordering::Greater,
                checker::Status::Lower | checker::Status::Upper => {
                    let Some(boxes) = in_force else {
                        return false;
                    };
                    let (free_lo, free_hi) = boxes.sides(var);
                    let v = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                    let at_lo = !free_lo && v == lo;
                    let at_hi = !free_hi && v == hi;
                    (sign != Ordering::Less || at_hi) && (sign != Ordering::Greater || at_lo)
                }
            });
        (feasible, optimal)
    }
}
