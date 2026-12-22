//! Sparse modular LU factorization modulo 61-bit primes with bidirectional Markowitz pivoting.
//!
//! Combines Harry M. Markowitz (1957), "The elimination form of the inverse and its application
//! to linear programming", Management Science 3(3):255-269, with John D. Dixon (1982), "Exact
//! solution of linear equations using p-adic expansions", Numerische Mathematik 40(1):137-141.
//! Factorizes over `P_1 = 2^61 - 1` or secondary prime `P_2 = 2^61 - 31` using intrusive row and
//! column degree-bucket lists, dense-scatter elimination, CSC `L` and CSR `U` storage, and
//! 64-entry deferred folding supporting both `B` and `B^T` solves from one factor.

use std::sync::atomic::{AtomicBool, Ordering};

mod pivot;

pub(super) const PRIME_BITS: u32 = 61;
pub(super) const MASK61: u128 = (1_u128 << PRIME_BITS) - 1;
pub(super) const PRIME: u64 = (1_u64 << PRIME_BITS) - 1;
pub(super) const SECONDARY_PRIME: u64 = (1_u64 << PRIME_BITS) - 31;

const DOT_CHUNK: usize = 64;

pub(super) trait PrimeSpec {
    const PRIME: u64;
    const P_U128: u128;
    const P_I128: i128;
    const COMPLEMENT: u128;
}

pub(super) struct PrimaryPrime;

impl PrimeSpec for PrimaryPrime {
    const PRIME: u64 = PRIME;
    const P_U128: u128 = (1_u128 << PRIME_BITS) - 1;
    const P_I128: i128 = (1_i128 << PRIME_BITS) - 1;
    const COMPLEMENT: u128 = 1;
}

pub(super) struct SecondaryPrime;

impl PrimeSpec for SecondaryPrime {
    const PRIME: u64 = SECONDARY_PRIME;
    const P_U128: u128 = (1_u128 << PRIME_BITS) - 31;
    const P_I128: i128 = (1_i128 << PRIME_BITS) - 31;
    const COMPLEMENT: u128 = 31;
}

#[derive(Clone, Debug)]
struct LowerTriangular {
    pivots: Vec<u32>,
    offsets: Vec<usize>,
    rows: Vec<u32>,
    factors: Vec<u64>,
}

#[derive(Clone, Copy, Debug)]
struct UpperPivot {
    row: u32,
    col: u32,
    inv_pivot: u64,
}

#[derive(Clone, Debug)]
struct UpperTriangular {
    pivots: Vec<UpperPivot>,
    offsets: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<u64>,
}

#[derive(Clone, Debug)]
pub(super) struct Factor {
    lower: LowerTriangular,
    upper: UpperTriangular,
}

impl Factor {
    pub(super) fn build<P: PrimeSpec>(
        unknowns: usize,
        mut rows: Vec<Vec<(u32, u64)>>,
        abort: Option<&AtomicBool>,
    ) -> Option<Factor> {
        if abort.is_some_and(|flag| flag.load(Ordering::Relaxed))
            || unknowns == 0
            || rows.len() != unknowns
        {
            return None;
        }

        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); unknowns];
        let mut col_deg = vec![0_u32; unknowns];
        let mut row_active = vec![true; unknowns];

        for (r, row) in rows.iter().enumerate() {
            if row.is_empty() {
                return None;
            }
            let r_u32 = u32::try_from(r).ok()?;
            for &(c, _) in row {
                let c_idx = c as usize;
                cols.get_mut(c_idx)?.push(r_u32);
                *col_deg.get_mut(c_idx)? += 1;
            }
        }
        if col_deg.contains(&0) {
            return None;
        }

        let mut row_buckets = pivot::Buckets::new(unknowns);
        let mut col_buckets = pivot::Buckets::new(unknowns);
        for r in (0..unknowns).rev() {
            let r_u32 = u32::try_from(r).ok()?;
            let deg = rows.get(r)?.len();
            row_buckets.insert(r_u32, deg)?;
        }
        for c in (0..unknowns).rev() {
            let c_u32 = u32::try_from(c).ok()?;
            let deg = *col_deg.get(c)? as usize;
            col_buckets.insert(c_u32, deg)?;
        }

        let mut l_piv = Vec::with_capacity(unknowns);
        let mut l_off = Vec::with_capacity(unknowns + 1);
        l_off.push(0);
        let mut l_rows = Vec::new();
        let mut l_factors = Vec::new();
        let mut u_pivots = Vec::with_capacity(unknowns);
        let mut u_off = Vec::with_capacity(unknowns + 1);
        u_off.push(0);
        let mut u_cols = Vec::new();
        let mut u_vals = Vec::new();

        let mut work_val = vec![0_u64; unknowns];
        let mut work_mark = vec![0_u32; unknowns];
        let mut stamp = 0_u32;
        let mut work_cols: Vec<u32> = Vec::new();

        let mut seen_row = vec![0_u32; unknowns];
        let mut row_stamp = 0_u32;
        let mut affected: Vec<u32> = Vec::new();
        let mut candidates: Vec<(usize, u32)> = Vec::with_capacity(pivot::MARKOWITZ_SEARCH);

        for _ in 0..unknowns {
            if abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return None;
            }
            let view = pivot::MarkowitzView {
                rows: &rows,
                row_active: &row_active,
                cols: &cols,
                col_deg: &col_deg,
            };
            let (pivot_row, pivot_col) =
                pivot::select_pivot(&view, &mut row_buckets, &mut col_buckets, &mut candidates)?;

            row_buckets.remove(pivot_row)?;
            *row_active.get_mut(pivot_row as usize)? = false;
            col_buckets.remove(pivot_col)?;

            let piv_entries = std::mem::take(rows.get_mut(pivot_row as usize)?);
            let mut pivot_val = 0_u64;
            let u_start = u_cols.len();
            for &(c, v) in &piv_entries {
                if c == pivot_col {
                    pivot_val = v;
                } else {
                    u_cols.push(c);
                    u_vals.push(v);
                    let deg = col_deg.get_mut(c as usize)?;
                    *deg = deg.checked_sub(1)?;
                    col_buckets.update(c, *deg as usize)?;
                }
            }
            let u_end = u_cols.len();
            let inv_pivot = inv_mod::<P>(pivot_val)?;
            u_pivots.push(UpperPivot {
                row: pivot_row,
                col: pivot_col,
                inv_pivot,
            });
            u_off.push(u_end);

            let raw_col = std::mem::take(cols.get_mut(pivot_col as usize)?);
            affected.clear();
            row_stamp = row_stamp.wrapping_add(1);
            if row_stamp == 0 {
                seen_row.fill(0);
                row_stamp = 1;
            }
            for r in raw_col {
                let r_idx = r as usize;
                if *row_active.get(r_idx)? {
                    let slot = seen_row.get_mut(r_idx)?;
                    if *slot != row_stamp {
                        *slot = row_stamp;
                        affected.push(r);
                    }
                }
            }

            let l_start = l_rows.len();
            let u_col_slice = u_cols.get(u_start..u_end)?;
            let u_val_slice = u_vals.get(u_start..u_end)?;

            for &other_r in &affected {
                if abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return None;
                }
                let other_idx = other_r as usize;
                let other_row = rows.get_mut(other_idx)?;
                let old_deg = other_row.len();

                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    work_mark.fill(0);
                    stamp = 1;
                }
                work_cols.clear();
                let mut other_val = 0_u64;
                for &(c, v) in other_row.iter() {
                    if c == pivot_col {
                        other_val = v;
                    } else {
                        let c_idx = c as usize;
                        *work_mark.get_mut(c_idx)? = stamp;
                        *work_val.get_mut(c_idx)? = v;
                        work_cols.push(c);
                    }
                }
                if other_val == 0 {
                    continue;
                }

                let factor = mul_mod::<P>(other_val, inv_pivot);
                l_rows.push(other_r);
                l_factors.push(factor);

                for (&c, &u_val) in u_col_slice.iter().zip(u_val_slice) {
                    let delta = mul_mod::<P>(factor, u_val);
                    let c_idx = c as usize;
                    let mark = work_mark.get_mut(c_idx)?;
                    if *mark == stamp {
                        let val_slot = work_val.get_mut(c_idx)?;
                        let updated = sub_mod::<P>(*val_slot, delta);
                        *val_slot = updated;
                        if updated == 0 {
                            let deg = col_deg.get_mut(c_idx)?;
                            *deg = deg.checked_sub(1)?;
                            col_buckets.update(c, *deg as usize)?;
                        }
                    } else if delta != 0 {
                        *mark = stamp;
                        *work_val.get_mut(c_idx)? = sub_mod::<P>(0, delta);
                        work_cols.push(c);
                        let deg = col_deg.get_mut(c_idx)?;
                        *deg += 1;
                        let cur_deg = *deg as usize;
                        col_buckets.update(c, cur_deg)?;
                        let col_list = cols.get_mut(c_idx)?;
                        col_list.push(other_r);
                        if col_list.len() > cur_deg.saturating_mul(3).saturating_add(16) {
                            col_list
                                .retain(|&r| row_active.get(r as usize).copied().unwrap_or(false));
                        }
                    }
                }

                other_row.clear();
                for &c in &work_cols {
                    let v = *work_val.get(c as usize)?;
                    if v != 0 {
                        other_row.push((c, v));
                    }
                }
                let new_deg = other_row.len();
                if new_deg == 0 {
                    return None;
                }
                if new_deg != old_deg {
                    row_buckets.update(other_r, new_deg)?;
                }
            }
            if l_rows.len() > l_start {
                l_piv.push(pivot_row);
                l_off.push(l_rows.len());
            }
        }

        Some(Factor {
            lower: LowerTriangular {
                pivots: l_piv,
                offsets: l_off,
                rows: l_rows,
                factors: l_factors,
            },
            upper: UpperTriangular {
                pivots: u_pivots,
                offsets: u_off,
                cols: u_cols,
                vals: u_vals,
            },
        })
    }

    pub(super) fn solve_into<P: PrimeSpec>(
        &self,
        rhs: &[u64],
        z: &mut [u64],
        x: &mut [u64],
    ) -> Option<()> {
        z.copy_from_slice(rhs);
        for (&pivot_row, range) in self.lower.pivots.iter().zip(self.lower.offsets.windows(2)) {
            let z_p = *z.get(pivot_row as usize)?;
            if z_p == 0 {
                continue;
            }
            let [start, end] = *range else {
                return None;
            };
            let rows = self.lower.rows.get(start..end)?;
            let factors = self.lower.factors.get(start..end)?;
            for (&row, &factor) in rows.iter().zip(factors) {
                let prod = mul_mod::<P>(factor, z_p);
                let slot = z.get_mut(row as usize)?;
                *slot = sub_mod::<P>(*slot, prod);
            }
        }

        x.fill(0);
        for (pivot, range) in self
            .upper
            .pivots
            .iter()
            .zip(self.upper.offsets.windows(2))
            .rev()
        {
            let [start, end] = *range else {
                return None;
            };
            let mut acc = *z.get(pivot.row as usize)?;
            let cols = self.upper.cols.get(start..end)?;
            let vals = self.upper.vals.get(start..end)?;
            if cols.len() <= DOT_CHUNK {
                let mut block = 0_u128;
                for (&col, &val) in cols.iter().zip(vals) {
                    let x_c = *x.get(col as usize)?;
                    block += u128::from(val) * u128::from(x_c);
                }
                if block != 0 {
                    acc = sub_mod::<P>(acc, fold_u128::<P>(block));
                }
            } else {
                for (col_chunk, val_chunk) in cols.chunks(DOT_CHUNK).zip(vals.chunks(DOT_CHUNK)) {
                    let mut block = 0_u128;
                    for (&col, &val) in col_chunk.iter().zip(val_chunk) {
                        let x_c = *x.get(col as usize)?;
                        block += u128::from(val) * u128::from(x_c);
                    }
                    if block != 0 {
                        acc = sub_mod::<P>(acc, fold_u128::<P>(block));
                    }
                }
            }
            *x.get_mut(pivot.col as usize)? = mul_mod::<P>(acc, pivot.inv_pivot);
        }

        Some(())
    }

    pub(super) fn solve_transpose_into<P: PrimeSpec>(
        &self,
        rhs: &[u64],
        acc: &mut [u64],
        y: &mut [u64],
    ) -> Option<()> {
        acc.copy_from_slice(rhs);
        y.fill(0);
        for (pivot, range) in self.upper.pivots.iter().zip(self.upper.offsets.windows(2)) {
            let val = mul_mod::<P>(*acc.get(pivot.col as usize)?, pivot.inv_pivot);
            *y.get_mut(pivot.row as usize)? = val;
            if val != 0 {
                let [start, end] = *range else {
                    return None;
                };
                let cols = self.upper.cols.get(start..end)?;
                let vals = self.upper.vals.get(start..end)?;
                for (&col, &u_val) in cols.iter().zip(vals) {
                    let slot = acc.get_mut(col as usize)?;
                    *slot = sub_mod::<P>(*slot, mul_mod::<P>(u_val, val));
                }
            }
        }

        for (&pivot_row, range) in self
            .lower
            .pivots
            .iter()
            .zip(self.lower.offsets.windows(2))
            .rev()
        {
            let [start, end] = *range else {
                return None;
            };
            let mut cur = *y.get(pivot_row as usize)?;
            let rows = self.lower.rows.get(start..end)?;
            let factors = self.lower.factors.get(start..end)?;
            if rows.len() <= DOT_CHUNK {
                let mut block = 0_u128;
                for (&row, &factor) in rows.iter().zip(factors) {
                    let y_t = *y.get(row as usize)?;
                    block += u128::from(factor) * u128::from(y_t);
                }
                if block != 0 {
                    cur = sub_mod::<P>(cur, fold_u128::<P>(block));
                }
            } else {
                for (row_chunk, factor_chunk) in
                    rows.chunks(DOT_CHUNK).zip(factors.chunks(DOT_CHUNK))
                {
                    let mut block = 0_u128;
                    for (&row, &factor) in row_chunk.iter().zip(factor_chunk) {
                        let y_t = *y.get(row as usize)?;
                        block += u128::from(factor) * u128::from(y_t);
                    }
                    if block != 0 {
                        cur = sub_mod::<P>(cur, fold_u128::<P>(block));
                    }
                }
            }
            *y.get_mut(pivot_row as usize)? = cur;
        }

        Some(())
    }
}

#[inline]
pub(super) fn fold_u128<P: PrimeSpec>(x: u128) -> u64 {
    let f1 = (x & MASK61) + P::COMPLEMENT * (x >> PRIME_BITS);
    let f2 = ((f1 & MASK61) + P::COMPLEMENT * (f1 >> PRIME_BITS)) as u64;
    if f2 >= P::PRIME { f2 - P::PRIME } else { f2 }
}

#[inline]
pub(super) fn sub_mod<P: PrimeSpec>(a: u64, b: u64) -> u64 {
    let diff = a.wrapping_sub(b);
    if a >= b {
        diff
    } else {
        diff.wrapping_add(P::PRIME)
    }
}

#[inline]
pub(super) fn mul_mod<P: PrimeSpec>(a: u64, b: u64) -> u64 {
    if P::COMPLEMENT == 1 {
        let p = u128::from(a) * u128::from(b);
        let lo = (p as u64) & P::PRIME;
        let hi = (p >> PRIME_BITS) as u64;
        let s = lo + hi;
        let r = (s & P::PRIME) + (s >> PRIME_BITS);
        if r >= P::PRIME { r - P::PRIME } else { r }
    } else {
        fold_u128::<P>(u128::from(a) * u128::from(b))
    }
}

fn pow_mod<P: PrimeSpec>(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1_u64;
    while exp != 0 {
        if (exp & 1) == 1 {
            acc = mul_mod::<P>(acc, base);
        }
        base = mul_mod::<P>(base, base);
        exp >>= 1;
    }

    acc
}

fn inv_mod<P: PrimeSpec>(a: u64) -> Option<u64> {
    if a == 0 {
        None
    } else {
        Some(pow_mod::<P>(a, P::PRIME - 2))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn asymmetric_column_sparse_factor_avoids_dense_column_fill_in() {
        // Asymmetric column-sparse LP-style matrix: 10 rows of length 6 touching dense columns
        // (exceeding MARKOWITZ_SEARCH = 8) while the remaining columns have degree 2 in length-10 rows.
        // Bidirectional Markowitz inspects column buckets directly and avoids dense-column fill-in.
        let n = 22_usize;
        let mut rows: Vec<Vec<(u32, u64)>> = Vec::with_capacity(n);
        for r in 0..10_usize {
            let mut row = Vec::new();
            for k in 0..6_usize {
                let col = u32::try_from((r + k) % 12).unwrap();
                row.push((col, u64::try_from(k + r + 1).unwrap()));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        for r in 10..n {
            let mut row = Vec::new();
            for c in 0..9_u32 {
                row.push((c, u64::from(c) + u64::try_from(r).unwrap()));
            }
            if r == 10 {
                for c in 10..n {
                    row.push((u32::try_from(c).unwrap(), 3));
                }
            } else {
                row.push((u32::try_from(r).unwrap(), 7));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        let factor = super::Factor::build::<super::PrimaryPrime>(n, rows.clone(), None).unwrap();
        let fill = factor.lower.rows.len() + factor.upper.cols.len();
        assert!(fill < 260, "fill={fill}");
        let rhs: Vec<u64> = (0..n).map(|i| (i as u64) + 1).collect();
        let (mut work, mut x) = (vec![0_u64; n], vec![0_u64; n]);
        factor
            .solve_into::<super::PrimaryPrime>(&rhs, &mut work, &mut x)
            .unwrap();
        for (row, &expected) in rows.iter().zip(&rhs) {
            let mut acc = 0_u128;
            for &(c, v) in row {
                acc += u128::from(v) * u128::from(x.get(c as usize).copied().unwrap());
            }
            assert_eq!(super::fold_u128::<super::PrimaryPrime>(acc), expected);
        }
    }
}
