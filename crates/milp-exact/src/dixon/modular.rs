//! Sparse modular LU factorization modulo 61-bit primes with bidirectional Markowitz pivoting.
//!
//! Combines Harry M. Markowitz (1957), "The elimination form of the inverse and its application
//! to linear programming", Management Science 3(3):255-269, with John D. Dixon (1982), "Exact
//! solution of linear equations using p-adic expansions", Numerische Mathematik 40(1):137-141.
//! Factorizes over `P_1 = 2^61 - 1` or secondary prime `P_2 = 2^61 - 31` using intrusive row and
//! column degree-bucket lists, dense-scatter elimination, CSC `L` and CSR `U` storage, and
//! 64-entry deferred folding supporting both `B` and `B^T` solves from one factor.

use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const PRIME_BITS: u32 = 61;
pub(super) const MASK61: u128 = (1_u128 << PRIME_BITS) - 1;
pub(super) const PRIME: u64 = (1_u64 << PRIME_BITS) - 1;
pub(super) const SECONDARY_PRIME: u64 = (1_u64 << PRIME_BITS) - 31;

const MARKOWITZ_SEARCH: usize = 8;
const NONE: u32 = u32::MAX;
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

#[derive(Clone, Copy, Debug)]
struct LowerEntry {
    row: u32,
    factor: u64,
}

#[derive(Clone, Debug)]
struct LowerTriangular {
    pivots: Vec<u32>,
    offsets: Vec<usize>,
    entries: Vec<LowerEntry>,
}

#[derive(Clone, Copy, Debug)]
struct UpperPivot {
    row: u32,
    col: u32,
    inv_pivot: u64,
}

#[derive(Clone, Copy, Debug)]
struct UpperEntry {
    col: u32,
    val: u64,
}

#[derive(Clone, Debug)]
struct UpperTriangular {
    pivots: Vec<UpperPivot>,
    offsets: Vec<usize>,
    entries: Vec<UpperEntry>,
}

#[derive(Clone, Debug)]
pub(super) struct Factor {
    lower: LowerTriangular,
    upper: UpperTriangular,
}

struct Buckets {
    head: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    deg: Vec<u32>,
    min_deg: usize,
}

impl Buckets {
    fn new(count: usize) -> Buckets {
        Buckets {
            head: vec![NONE; count + 1],
            prev: vec![NONE; count],
            next: vec![NONE; count],
            deg: vec![NONE; count],
            min_deg: count + 1,
        }
    }

    fn insert(&mut self, id: u32, degree: usize) -> Option<()> {
        let idx = id as usize;
        let head = *self.head.get(degree)?;
        *self.deg.get_mut(idx)? = u32::try_from(degree).ok()?;
        *self.prev.get_mut(idx)? = NONE;
        *self.next.get_mut(idx)? = head;
        if head != NONE {
            *self.prev.get_mut(head as usize)? = id;
        }
        *self.head.get_mut(degree)? = id;
        if degree < self.min_deg {
            self.min_deg = degree;
        }
        Some(())
    }

    fn remove(&mut self, id: u32) -> Option<()> {
        let idx = id as usize;
        let degree = *self.deg.get(idx)?;
        if degree == NONE {
            return Some(());
        }
        let prev = *self.prev.get(idx)?;
        let next = *self.next.get(idx)?;
        if prev != NONE {
            *self.next.get_mut(prev as usize)? = next;
        } else {
            *self.head.get_mut(degree as usize)? = next;
        }
        if next != NONE {
            *self.prev.get_mut(next as usize)? = prev;
        }
        *self.prev.get_mut(idx)? = NONE;
        *self.next.get_mut(idx)? = NONE;
        *self.deg.get_mut(idx)? = NONE;
        Some(())
    }

    fn update(&mut self, id: u32, new_degree: usize) -> Option<()> {
        let cur = *self.deg.get(id as usize)?;
        if cur != NONE && cur as usize == new_degree {
            return Some(());
        }
        self.remove(id)?;
        self.insert(id, new_degree)
    }

    fn min_nonempty(&mut self) -> Option<(usize, u32)> {
        while let Some(&h) = self.head.get(self.min_deg) {
            if h != NONE {
                return Some((self.min_deg, h));
            }
            self.min_deg += 1;
        }
        None
    }

    fn take_smallest(&mut self, limit: usize, out: &mut Vec<(usize, u32)>) {
        out.clear();
        let _ = self.min_nonempty();
        let mut d = self.min_deg;
        while out.len() < limit {
            let Some(&mut_head) = self.head.get(d) else {
                break;
            };
            let mut cur = mut_head;
            while cur != NONE && out.len() < limit {
                out.push((d, cur));
                cur = self.next.get(cur as usize).copied().unwrap_or(NONE);
            }
            d += 1;
        }
    }
}

struct MarkowitzView<'a> {
    rows: &'a [Vec<(u32, u64)>],
    row_active: &'a [bool],
    cols: &'a [Vec<u32>],
    col_deg: &'a [u32],
}

#[derive(Clone, Copy)]
struct MarkowitzCandidate {
    score: usize,
    tie_deg: usize,
    c_minus: usize,
    row: u32,
    col: u32,
}

impl MarkowitzCandidate {
    #[inline]
    fn key(self) -> (usize, usize, usize, u32, u32) {
        (self.score, self.tie_deg, self.c_minus, self.row, self.col)
    }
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

        let mut row_buckets = Buckets::new(unknowns);
        let mut col_buckets = Buckets::new(unknowns);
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
        let mut l_entries = Vec::new();
        let mut u_pivots = Vec::with_capacity(unknowns);
        let mut u_off = Vec::with_capacity(unknowns + 1);
        u_off.push(0);
        let mut u_entries = Vec::new();

        let mut work_val = vec![0_u64; unknowns];
        let mut work_mark = vec![0_u32; unknowns];
        let mut stamp = 0_u32;
        let mut work_cols: Vec<u32> = Vec::new();

        let mut seen_row = vec![0_u32; unknowns];
        let mut row_stamp = 0_u32;
        let mut affected: Vec<u32> = Vec::new();
        let mut candidates: Vec<(usize, u32)> = Vec::with_capacity(MARKOWITZ_SEARCH);

        for _ in 0..unknowns {
            if abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return None;
            }
            let view = MarkowitzView {
                rows: &rows,
                row_active: &row_active,
                cols: &cols,
                col_deg: &col_deg,
            };
            let (pivot_row, pivot_col) =
                Factor::select_pivot(&view, &mut row_buckets, &mut col_buckets, &mut candidates)?;

            row_buckets.remove(pivot_row)?;
            *row_active.get_mut(pivot_row as usize)? = false;
            col_buckets.remove(pivot_col)?;

            let piv_entries = std::mem::take(rows.get_mut(pivot_row as usize)?);
            let mut pivot_val = 0_u64;
            let u_start = u_entries.len();
            for &(c, v) in &piv_entries {
                if c == pivot_col {
                    pivot_val = v;
                } else {
                    u_entries.push(UpperEntry { col: c, val: v });
                    let deg = col_deg.get_mut(c as usize)?;
                    *deg = deg.checked_sub(1)?;
                    col_buckets.update(c, *deg as usize)?;
                }
            }
            let u_end = u_entries.len();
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

            let l_start = l_entries.len();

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
                l_entries.push(LowerEntry {
                    row: other_r,
                    factor,
                });

                for entry in u_entries.get(u_start..u_end)? {
                    let delta = mul_mod::<P>(factor, entry.val);
                    let c = entry.col;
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
            if l_entries.len() > l_start {
                l_piv.push(pivot_row);
                l_off.push(l_entries.len());
            }
        }

        Some(Factor {
            lower: LowerTriangular {
                pivots: l_piv,
                offsets: l_off,
                entries: l_entries,
            },
            upper: UpperTriangular {
                pivots: u_pivots,
                offsets: u_off,
                entries: u_entries,
            },
        })
    }

    fn select_pivot(
        view: &MarkowitzView<'_>,
        row_buckets: &mut Buckets,
        col_buckets: &mut Buckets,
        candidates: &mut Vec<(usize, u32)>,
    ) -> Option<(u32, u32)> {
        let (r_len, r_idx) = row_buckets.min_nonempty()?;
        let (c_len, c_idx) = col_buckets.min_nonempty()?;
        if r_len == 0 || c_len == 0 {
            return None;
        }
        if r_len == 1 {
            let &(pivot_col, _) = view.rows.get(r_idx as usize)?.first()?;
            return Some((r_idx, pivot_col));
        }
        if c_len == 1 {
            for &r in view.cols.get(c_idx as usize)? {
                let r_u = r as usize;
                if *view.row_active.get(r_u)?
                    && view.rows.get(r_u)?.iter().any(|&(c, _)| c == c_idx)
                {
                    return Some((r, c_idx));
                }
            }
            return None;
        }

        let min_r_minus = r_len - 1;
        let min_c_minus = c_len - 1;
        let theoretical_min = min_r_minus.saturating_mul(min_c_minus);
        let mut best: Option<MarkowitzCandidate> = None;

        if r_len <= c_len {
            scan_row_candidates(view, row_buckets, candidates, min_c_minus, false, &mut best)?;
            if best.is_none_or(|prev| prev.score > theoretical_min) {
                scan_col_candidates(view, col_buckets, candidates, min_r_minus, true, &mut best)?;
            }
        } else {
            scan_col_candidates(view, col_buckets, candidates, min_r_minus, false, &mut best)?;
            if best.is_none_or(|prev| prev.score > theoretical_min) {
                scan_row_candidates(view, row_buckets, candidates, min_c_minus, true, &mut best)?;
            }
        }

        best.map(|cand| (cand.row, cand.col))
    }

    pub(super) fn solve_into<P: PrimeSpec>(
        &self,
        rhs: &[u64],
        z: &mut [u64],
        x: &mut [u64],
    ) -> Option<()> {
        z.copy_from_slice(rhs);
        for (idx, &pivot_row) in self.lower.pivots.iter().enumerate() {
            let z_p = *z.get(pivot_row as usize)?;
            if z_p == 0 {
                continue;
            }
            let start = *self.lower.offsets.get(idx)?;
            let end = *self.lower.offsets.get(idx + 1)?;
            for entry in self.lower.entries.get(start..end)? {
                let prod = mul_mod::<P>(entry.factor, z_p);
                let slot = z.get_mut(entry.row as usize)?;
                *slot = sub_mod::<P>(*slot, prod);
            }
        }

        x.fill(0);
        for (idx, pivot) in self.upper.pivots.iter().enumerate().rev() {
            let start = *self.upper.offsets.get(idx)?;
            let end = *self.upper.offsets.get(idx + 1)?;
            let mut acc = *z.get(pivot.row as usize)?;
            for chunk in self.upper.entries.get(start..end)?.chunks(DOT_CHUNK) {
                let mut block = 0_u128;
                for entry in chunk {
                    let x_c = *x.get(entry.col as usize)?;
                    block += u128::from(entry.val) * u128::from(x_c);
                }
                if block != 0 {
                    acc = sub_mod::<P>(acc, fold_u128::<P>(block));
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
        for (idx, pivot) in self.upper.pivots.iter().enumerate() {
            let val = mul_mod::<P>(*acc.get(pivot.col as usize)?, pivot.inv_pivot);
            *y.get_mut(pivot.row as usize)? = val;
            if val != 0 {
                let start = *self.upper.offsets.get(idx)?;
                let end = *self.upper.offsets.get(idx + 1)?;
                for entry in self.upper.entries.get(start..end)? {
                    let slot = acc.get_mut(entry.col as usize)?;
                    *slot = sub_mod::<P>(*slot, mul_mod::<P>(entry.val, val));
                }
            }
        }

        for (idx, &pivot_row) in self.lower.pivots.iter().enumerate().rev() {
            let start = *self.lower.offsets.get(idx)?;
            let end = *self.lower.offsets.get(idx + 1)?;
            let mut cur = *y.get(pivot_row as usize)?;
            for chunk in self.lower.entries.get(start..end)?.chunks(DOT_CHUNK) {
                let mut block = 0_u128;
                for entry in chunk {
                    let y_t = *y.get(entry.row as usize)?;
                    block += u128::from(entry.factor) * u128::from(y_t);
                }
                if block != 0 {
                    cur = sub_mod::<P>(cur, fold_u128::<P>(block));
                }
            }
            *y.get_mut(pivot_row as usize)? = cur;
        }

        Some(())
    }
}

fn scan_row_candidates(
    view: &MarkowitzView<'_>,
    row_buckets: &mut Buckets,
    candidates: &mut Vec<(usize, u32)>,
    min_c_minus: usize,
    strict_improve: bool,
    best: &mut Option<MarkowitzCandidate>,
) -> Option<()> {
    row_buckets.take_smallest(MARKOWITZ_SEARCH, candidates);
    for &(len, r) in candidates.iter() {
        let r_minus = len.saturating_sub(1);
        let lb = r_minus.saturating_mul(min_c_minus);
        if best.is_some_and(|prev| {
            if strict_improve {
                lb >= prev.score
            } else {
                lb > prev.score
            }
        }) {
            break;
        }
        let row = view.rows.get(r as usize)?;
        for &(c, _) in row {
            let c_minus = (*view.col_deg.get(c as usize)? as usize).saturating_sub(1);
            let cand = MarkowitzCandidate {
                score: r_minus.saturating_mul(c_minus),
                tie_deg: r_minus.saturating_add(c_minus),
                c_minus,
                row: r,
                col: c,
            };
            if best.is_none_or(|prev| cand.key() < prev.key()) {
                *best = Some(cand);
            }
        }
    }

    Some(())
}

fn scan_col_candidates(
    view: &MarkowitzView<'_>,
    col_buckets: &mut Buckets,
    candidates: &mut Vec<(usize, u32)>,
    min_r_minus: usize,
    strict_improve: bool,
    best: &mut Option<MarkowitzCandidate>,
) -> Option<()> {
    col_buckets.take_smallest(MARKOWITZ_SEARCH, candidates);
    for &(len, c) in candidates.iter() {
        let c_minus = len.saturating_sub(1);
        let lb = min_r_minus.saturating_mul(c_minus);
        if best.is_some_and(|prev| {
            if strict_improve {
                lb >= prev.score
            } else {
                lb > prev.score
            }
        }) {
            break;
        }
        for &r in view.cols.get(c as usize)? {
            let r_idx = r as usize;
            if !*view.row_active.get(r_idx)? {
                continue;
            }
            let row = view.rows.get(r_idx)?;
            let r_minus = row.len().saturating_sub(1);
            let cand = MarkowitzCandidate {
                score: r_minus.saturating_mul(c_minus),
                tie_deg: r_minus.saturating_add(c_minus),
                c_minus,
                row: r,
                col: c,
            };
            if best.is_some_and(|prev| cand.key() >= prev.key()) {
                continue;
            }
            if !row.iter().any(|&(col, _)| col == c) {
                continue;
            }
            *best = Some(cand);
        }
    }

    Some(())
}

#[inline]
pub(super) fn fold_u128<P: PrimeSpec>(x: u128) -> u64 {
    let f1 = (x & MASK61) + P::COMPLEMENT * (x >> PRIME_BITS);
    let f2 = (f1 & MASK61) + P::COMPLEMENT * (f1 >> PRIME_BITS);
    if f2 >= P::P_U128 {
        (f2 - P::P_U128) as u64
    } else {
        f2 as u64
    }
}

#[inline]
pub(super) fn sub_mod<P: PrimeSpec>(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { P::PRIME - (b - a) }
}

#[inline]
pub(super) fn mul_mod<P: PrimeSpec>(a: u64, b: u64) -> u64 {
    fold_u128::<P>(u128::from(a) * u128::from(b))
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
    use super::{Factor, PrimaryPrime, fold_u128};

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
        let factor = Factor::build::<PrimaryPrime>(n, rows.clone(), None).unwrap();
        let fill = factor.lower.entries.len() + factor.upper.entries.len();
        assert!(fill < 260, "fill={fill}");
        let rhs: Vec<u64> = (0..n).map(|i| (i as u64) + 1).collect();
        let (mut work, mut x) = (vec![0_u64; n], vec![0_u64; n]);
        factor
            .solve_into::<PrimaryPrime>(&rhs, &mut work, &mut x)
            .unwrap();
        for (row, &expected) in rows.iter().zip(&rhs) {
            let mut acc = 0_u128;
            for &(c, v) in row {
                acc += u128::from(v) * u128::from(x.get(c as usize).copied().unwrap());
            }
            assert_eq!(fold_u128::<PrimaryPrime>(acc), expected);
        }
    }
}
