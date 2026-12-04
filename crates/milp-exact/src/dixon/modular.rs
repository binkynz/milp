//! Sparse modular LU factorization modulo `P = 2^61 - 1` with Markowitz pivot selection.
//!
//! Combines Harry M. Markowitz (1957), "The elimination form of the inverse and its application
//! to linear programming", Management Science 3(3):255-269, with John D. Dixon (1982), "Exact
//! solution of linear equations using p-adic expansions", Numerische Mathematik 40(1):137-141.
//! Uses intrusive degree-bucket lists, dense-scatter elimination, CSC `L` and CSR `U` storage,
//! and 64-entry deferred Mersenne folding supporting both `B` and `B^T` solves from one factor.

pub(super) const PRIME: u64 = (1_u64 << 61) - 1;
pub(super) const P_U128: u128 = (1_u128 << 61) - 1;
pub(super) const P_I128: i128 = (1_i128 << 61) - 1;

const MARKOWITZ_SEARCH: usize = 8;
const NONE: u32 = u32::MAX;
const DOT_CHUNK: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct Factor {
    l_piv: Vec<u32>,
    l_off: Vec<usize>,
    l_row: Vec<u32>,
    l_val: Vec<u64>,
    u_meta: Vec<(u32, u32, u64)>,
    u_off: Vec<usize>,
    u_col: Vec<u32>,
    u_val: Vec<u64>,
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

impl Factor {
    pub(super) fn build(unknowns: usize, mut rows: Vec<Vec<(u32, u64)>>) -> Option<Factor> {
        if unknowns == 0 || rows.len() != unknowns {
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
        let mut l_row = Vec::new();
        let mut l_val = Vec::new();
        let mut u_meta = Vec::with_capacity(unknowns);
        let mut u_off = Vec::with_capacity(unknowns + 1);
        u_off.push(0);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();

        let mut work_val = vec![0_u64; unknowns];
        let mut work_mark = vec![0_u32; unknowns];
        let mut stamp = 0_u32;
        let mut work_cols: Vec<u32> = Vec::new();

        let mut seen_row = vec![0_u32; unknowns];
        let mut row_stamp = 0_u32;
        let mut affected: Vec<u32> = Vec::new();
        let mut candidates: Vec<(usize, u32)> = Vec::with_capacity(MARKOWITZ_SEARCH);

        for _ in 0..unknowns {
            let (pivot_row, pivot_col) = Factor::select_pivot(
                &rows,
                &row_active,
                &cols,
                &col_deg,
                &mut row_buckets,
                &mut col_buckets,
                &mut candidates,
            )?;

            row_buckets.remove(pivot_row)?;
            *row_active.get_mut(pivot_row as usize)? = false;
            col_buckets.remove(pivot_col)?;

            let piv_entries = std::mem::take(rows.get_mut(pivot_row as usize)?);
            let mut pivot_val = 0_u64;
            let u_start = u_col.len();
            for &(c, v) in &piv_entries {
                if c == pivot_col {
                    pivot_val = v;
                } else {
                    u_col.push(c);
                    u_val.push(v);
                    let deg = col_deg.get_mut(c as usize)?;
                    *deg = deg.checked_sub(1)?;
                    col_buckets.update(c, *deg as usize)?;
                }
            }
            let u_end = u_col.len();
            let inv_pivot = inv_mod(pivot_val)?;
            u_meta.push((pivot_row, pivot_col, inv_pivot));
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

            let off_cols = u_col.get(u_start..u_end)?;
            let off_vals = u_val.get(u_start..u_end)?;
            let l_start = l_row.len();

            for &other_r in &affected {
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

                let factor = mul_mod(other_val, inv_pivot);
                l_row.push(other_r);
                l_val.push(factor);

                for (&c, &v) in off_cols.iter().zip(off_vals) {
                    let delta = mul_mod(factor, v);
                    let c_idx = c as usize;
                    let mark = work_mark.get_mut(c_idx)?;
                    if *mark == stamp {
                        let val_slot = work_val.get_mut(c_idx)?;
                        let updated = sub_mod(*val_slot, delta);
                        *val_slot = updated;
                        if updated == 0 {
                            let deg = col_deg.get_mut(c_idx)?;
                            *deg = deg.checked_sub(1)?;
                            col_buckets.update(c, *deg as usize)?;
                        }
                    } else if delta != 0 {
                        *mark = stamp;
                        *work_val.get_mut(c_idx)? = sub_mod(0, delta);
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
            if l_row.len() > l_start {
                l_piv.push(pivot_row);
                l_off.push(l_row.len());
            }
        }

        Some(Factor {
            l_piv,
            l_off,
            l_row,
            l_val,
            u_meta,
            u_off,
            u_col,
            u_val,
        })
    }

    fn select_pivot(
        rows: &[Vec<(u32, u64)>],
        row_active: &[bool],
        cols: &[Vec<u32>],
        col_deg: &[u32],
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
            let &(pivot_col, _) = rows.get(r_idx as usize)?.first()?;
            return Some((r_idx, pivot_col));
        }
        if c_len == 1 {
            for &r in cols.get(c_idx as usize)? {
                let r_u = r as usize;
                if *row_active.get(r_u)? && rows.get(r_u)?.iter().any(|&(c, _)| c == c_idx) {
                    return Some((r, c_idx));
                }
            }
            return None;
        }

        row_buckets.take_smallest(MARKOWITZ_SEARCH, candidates);
        let mut best: Option<((usize, u32, u32), (u32, u32))> = None;
        for &(len, r) in candidates.iter() {
            let row = rows.get(r as usize)?;
            let r_minus = len.saturating_sub(1);
            for &(c, _) in row {
                let c_minus = (*col_deg.get(c as usize)? as usize).saturating_sub(1);
                let score = r_minus.saturating_mul(c_minus);
                let key = (score, r, c);
                if best.is_none_or(|(best_key, _)| key < best_key) {
                    best = Some((key, (r, c)));
                }
            }
        }

        best.map(|(_, pair)| pair)
    }

    pub(super) fn solve_into(&self, rhs: &[u64], z: &mut [u64], x: &mut [u64]) -> Option<()> {
        z.copy_from_slice(rhs);
        for (idx, &pivot_row) in self.l_piv.iter().enumerate() {
            let z_p = *z.get(pivot_row as usize)?;
            if z_p == 0 {
                continue;
            }
            let start = *self.l_off.get(idx)?;
            let end = *self.l_off.get(idx + 1)?;
            let targets = self.l_row.get(start..end)?;
            let factors = self.l_val.get(start..end)?;
            for (&target_row, &factor) in targets.iter().zip(factors) {
                let prod = mul_mod(factor, z_p);
                let slot = z.get_mut(target_row as usize)?;
                *slot = sub_mod(*slot, prod);
            }
        }

        x.fill(0);
        for (idx, &(pivot_row, pivot_col, inv_pivot)) in self.u_meta.iter().enumerate().rev() {
            let start = *self.u_off.get(idx)?;
            let end = *self.u_off.get(idx + 1)?;
            let cols = self.u_col.get(start..end)?;
            let vals = self.u_val.get(start..end)?;
            let mut acc = *z.get(pivot_row as usize)?;
            for (col_chunk, val_chunk) in cols.chunks(DOT_CHUNK).zip(vals.chunks(DOT_CHUNK)) {
                let mut block = 0_u128;
                for (&col, &val) in col_chunk.iter().zip(val_chunk) {
                    let x_c = *x.get(col as usize)?;
                    block += u128::from(val) * u128::from(x_c);
                }
                if block != 0 {
                    acc = sub_mod(acc, fold_u128(block));
                }
            }
            *x.get_mut(pivot_col as usize)? = mul_mod(acc, inv_pivot);
        }

        Some(())
    }

    pub(super) fn solve_transpose_into(
        &self,
        rhs: &[u64],
        acc: &mut [u64],
        y: &mut [u64],
    ) -> Option<()> {
        acc.copy_from_slice(rhs);
        y.fill(0);
        for (idx, &(pivot_row, pivot_col, inv_pivot)) in self.u_meta.iter().enumerate() {
            let val = mul_mod(*acc.get(pivot_col as usize)?, inv_pivot);
            *y.get_mut(pivot_row as usize)? = val;
            if val != 0 {
                let start = *self.u_off.get(idx)?;
                let end = *self.u_off.get(idx + 1)?;
                let cols = self.u_col.get(start..end)?;
                let vals = self.u_val.get(start..end)?;
                for (&col, &entry) in cols.iter().zip(vals) {
                    let slot = acc.get_mut(col as usize)?;
                    *slot = sub_mod(*slot, mul_mod(entry, val));
                }
            }
        }

        for (idx, &pivot_row) in self.l_piv.iter().enumerate().rev() {
            let start = *self.l_off.get(idx)?;
            let end = *self.l_off.get(idx + 1)?;
            let targets = self.l_row.get(start..end)?;
            let factors = self.l_val.get(start..end)?;
            let mut cur = *y.get(pivot_row as usize)?;
            for (row_chunk, val_chunk) in targets.chunks(DOT_CHUNK).zip(factors.chunks(DOT_CHUNK)) {
                let mut block = 0_u128;
                for (&target_row, &factor) in row_chunk.iter().zip(val_chunk) {
                    let y_t = *y.get(target_row as usize)?;
                    block += u128::from(factor) * u128::from(y_t);
                }
                if block != 0 {
                    cur = sub_mod(cur, fold_u128(block));
                }
            }
            *y.get_mut(pivot_row as usize)? = cur;
        }

        Some(())
    }
}

#[inline]
pub(super) fn fold_u128(x: u128) -> u64 {
    let f1 = (x & P_U128) + (x >> 61);
    let f2 = (f1 & P_U128) + (f1 >> 61);
    if f2 >= P_U128 {
        (f2 - P_U128) as u64
    } else {
        f2 as u64
    }
}

#[inline]
pub(super) fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { PRIME - (b - a) }
}

#[inline]
pub(super) fn mul_mod(a: u64, b: u64) -> u64 {
    let prod = u128::from(a) * u128::from(b);
    let folded = (prod & P_U128) + (prod >> 61);
    let reduced = (folded & P_U128) + (folded >> 61);
    if reduced >= P_U128 {
        (reduced - P_U128) as u64
    } else {
        reduced as u64
    }
}

fn pow_mod(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1_u64;
    while exp != 0 {
        if (exp & 1) == 1 {
            acc = mul_mod(acc, base);
        }
        base = mul_mod(base, base);
        exp >>= 1;
    }

    acc
}

fn inv_mod(a: u64) -> Option<u64> {
    if a == 0 {
        None
    } else {
        Some(pow_mod(a, PRIME - 2))
    }
}
