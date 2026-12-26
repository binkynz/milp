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

use crate::integer;
pub(super) use crate::integer::mersenne::{MASK61, PRIME_BITS};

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
    const PRIME: u64 = integer::MERSENNE_61;
    const P_U128: u128 = MASK61;
    const P_I128: i128 = MASK61 as i128;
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

/// One row unpacked into a dense accumulator, with stamped entries marking the live columns.
struct ScatterRow {
    vals: Vec<u64>,
    marks: Vec<u32>,
    stamp: u32,
    cols: Vec<u32>,
}

impl ScatterRow {
    fn new(unknowns: usize) -> ScatterRow {
        ScatterRow {
            vals: vec![0; unknowns],
            marks: vec![0; unknowns],
            stamp: 0,
            cols: Vec::new(),
        }
    }

    /// Scatters `row` without its `skip_col` entry, whose value is returned (`0` if absent).
    #[inline]
    fn load(&mut self, row: &[(u32, u64)], skip_col: u32) -> Option<u64> {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marks.fill(0);
            self.stamp = 1;
        }
        self.cols.clear();
        let mut skipped = 0_u64;
        for &(c, v) in row {
            if c == skip_col {
                skipped = v;
            } else {
                let c_idx = c as usize;
                *self.marks.get_mut(c_idx)? = self.stamp;
                *self.vals.get_mut(c_idx)? = v;
                self.cols.push(c);
            }
        }

        Some(skipped)
    }

    /// Gathers the nonzero entries back into `row`.
    #[inline]
    fn store(&self, row: &mut Vec<(u32, u64)>) -> Option<()> {
        row.clear();
        for &c in &self.cols {
            let v = *self.vals.get(c as usize)?;
            if v != 0 {
                row.push((c, v));
            }
        }

        Some(())
    }
}

/// Active submatrix, degree buckets, and factors accumulated while [`Factor::build`] eliminates.
struct Elimination {
    rows: Vec<Vec<(u32, u64)>>,
    row_active: Vec<bool>,
    cols: Vec<Vec<u32>>,
    col_deg: Vec<u32>,
    row_buckets: pivot::Buckets,
    col_buckets: pivot::Buckets,
    scatter: ScatterRow,
    seen_row: Vec<u32>,
    row_stamp: u32,
    lower: LowerTriangular,
    upper: UpperTriangular,
}

impl Elimination {
    fn new(unknowns: usize, rows: Vec<Vec<(u32, u64)>>) -> Option<Elimination> {
        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); unknowns];
        let mut col_deg = vec![0_u32; unknowns];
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
            let deg = rows.get(r)?.len();
            row_buckets.insert(u32::try_from(r).ok()?, deg)?;
        }
        for c in (0..unknowns).rev() {
            let deg = *col_deg.get(c)? as usize;
            col_buckets.insert(u32::try_from(c).ok()?, deg)?;
        }

        let mut offsets = Vec::with_capacity(unknowns + 1);
        offsets.push(0);
        Some(Elimination {
            rows,
            row_active: vec![true; unknowns],
            cols,
            col_deg,
            row_buckets,
            col_buckets,
            scatter: ScatterRow::new(unknowns),
            seen_row: vec![0; unknowns],
            row_stamp: 0,
            lower: LowerTriangular {
                pivots: Vec::with_capacity(unknowns),
                offsets: offsets.clone(),
                rows: Vec::new(),
                factors: Vec::new(),
            },
            upper: UpperTriangular {
                pivots: Vec::with_capacity(unknowns),
                offsets,
                cols: Vec::new(),
                vals: Vec::new(),
            },
        })
    }

    fn select_pivot(&mut self, candidates: &mut Vec<(usize, u32)>) -> Option<(u32, u32)> {
        let view = pivot::MarkowitzView {
            rows: &self.rows,
            row_active: &self.row_active,
            cols: &self.cols,
            col_deg: &self.col_deg,
        };
        pivot::select_pivot(
            &view,
            &mut self.row_buckets,
            &mut self.col_buckets,
            candidates,
        )
    }

    /// Moves the pivot row into the upper factor and returns the inverse of its pivot value.
    fn retire_pivot<P: PrimeSpec>(&mut self, pivot_row: u32, pivot_col: u32) -> Option<u64> {
        self.row_buckets.remove(pivot_row)?;
        *self.row_active.get_mut(pivot_row as usize)? = false;
        self.col_buckets.remove(pivot_col)?;

        let mut pivot_val = 0_u64;
        for (c, v) in std::mem::take(self.rows.get_mut(pivot_row as usize)?) {
            if c == pivot_col {
                pivot_val = v;
            } else {
                self.upper.cols.push(c);
                self.upper.vals.push(v);
                let deg = self.col_deg.get_mut(c as usize)?;
                *deg = deg.checked_sub(1)?;
                self.col_buckets.update(c, *deg as usize)?;
            }
        }
        let inv_pivot = inv_mod::<P>(pivot_val)?;
        self.upper.pivots.push(UpperPivot {
            row: pivot_row,
            col: pivot_col,
            inv_pivot,
        });
        self.upper.offsets.push(self.upper.cols.len());

        Some(inv_pivot)
    }

    /// Drains the pivot column's list into `affected`, keeping each active row once.
    fn collect_affected(&mut self, pivot_col: u32, affected: &mut Vec<u32>) -> Option<()> {
        affected.clear();
        self.row_stamp = self.row_stamp.wrapping_add(1);
        if self.row_stamp == 0 {
            self.seen_row.fill(0);
            self.row_stamp = 1;
        }
        for r in std::mem::take(self.cols.get_mut(pivot_col as usize)?) {
            let r_idx = r as usize;
            if *self.row_active.get(r_idx)? {
                let slot = self.seen_row.get_mut(r_idx)?;
                if *slot != self.row_stamp {
                    *slot = self.row_stamp;
                    affected.push(r);
                }
            }
        }

        Some(())
    }

    /// Eliminates `pivot_col` from row `target` with the pivot row stored from `u_start` on.
    fn eliminate_row<P: PrimeSpec>(
        &mut self,
        target: u32,
        pivot_col: u32,
        inv_pivot: u64,
        u_start: usize,
    ) -> Option<()> {
        let row = self.rows.get_mut(target as usize)?;
        let old_deg = row.len();
        let scatter = &mut self.scatter;
        let target_val = scatter.load(row, pivot_col)?;
        if target_val == 0 {
            return Some(());
        }
        let factor = mul_mod::<P>(target_val, inv_pivot);
        self.lower.rows.push(target);
        self.lower.factors.push(factor);

        let u_cols = self.upper.cols.get(u_start..)?;
        let u_vals = self.upper.vals.get(u_start..)?;
        for (&c, &u_val) in u_cols.iter().zip(u_vals) {
            let delta = mul_mod::<P>(factor, u_val);
            let c_idx = c as usize;
            let mark = scatter.marks.get_mut(c_idx)?;
            if *mark == scatter.stamp {
                let val_slot = scatter.vals.get_mut(c_idx)?;
                let updated = sub_mod::<P>(*val_slot, delta);
                *val_slot = updated;
                if updated == 0 {
                    let deg = self.col_deg.get_mut(c_idx)?;
                    *deg = deg.checked_sub(1)?;
                    self.col_buckets.update(c, *deg as usize)?;
                }
            } else if delta != 0 {
                *mark = scatter.stamp;
                *scatter.vals.get_mut(c_idx)? = sub_mod::<P>(0, delta);
                scatter.cols.push(c);
                let deg = self.col_deg.get_mut(c_idx)?;
                *deg += 1;
                let cur_deg = *deg as usize;
                self.col_buckets.update(c, cur_deg)?;
                let col_list = self.cols.get_mut(c_idx)?;
                col_list.push(target);
                if col_list.len() > cur_deg.saturating_mul(3).saturating_add(16) {
                    let row_active = &self.row_active;
                    col_list.retain(|&r| row_active.get(r as usize).copied().unwrap_or(false));
                }
            }
        }

        scatter.store(row)?;
        let new_deg = row.len();
        if new_deg == 0 {
            return None;
        }
        if new_deg != old_deg {
            self.row_buckets.update(target, new_deg)?;
        }

        Some(())
    }
}

impl Factor {
    pub(super) fn build<P: PrimeSpec>(
        unknowns: usize,
        rows: Vec<Vec<(u32, u64)>>,
        abort: Option<&AtomicBool>,
    ) -> Option<Factor> {
        let is_aborted = || abort.is_some_and(|flag| flag.load(Ordering::Relaxed));
        if is_aborted() || unknowns == 0 || rows.len() != unknowns {
            return None;
        }

        let mut state = Elimination::new(unknowns, rows)?;
        let mut affected: Vec<u32> = Vec::new();
        let mut candidates: Vec<(usize, u32)> = Vec::with_capacity(pivot::MARKOWITZ_SEARCH);
        for _ in 0..unknowns {
            if is_aborted() {
                return None;
            }
            let (pivot_row, pivot_col) = state.select_pivot(&mut candidates)?;
            let u_start = state.upper.cols.len();
            let l_start = state.lower.rows.len();
            let inv_pivot = state.retire_pivot::<P>(pivot_row, pivot_col)?;
            state.collect_affected(pivot_col, &mut affected)?;
            for &target in &affected {
                if is_aborted() {
                    return None;
                }
                state.eliminate_row::<P>(target, pivot_col, inv_pivot, u_start)?;
            }
            if state.lower.rows.len() > l_start {
                state.lower.pivots.push(pivot_row);
                state.lower.offsets.push(state.lower.rows.len());
            }
        }

        Some(Factor {
            lower: state.lower,
            upper: state.upper,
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
        integer::mul_mod_mersenne(a, b)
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
