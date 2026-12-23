//! Exact basis solves split into a triangular border and one p-adic core.
//!
//! Row singletons (leading) and column singletons (trailing) of a basis `B` peel off in linear
//! time and are solved by exact substitution. Only the remaining core meets p-adic lifting, whose
//! per-unknown reconstruction grows with the square of the common denominator width.
//!
//! In block-triangular terms the border holds every 1x1 diagonal block that no larger block
//! separates from an end of the ordering. Larger blocks stay together: solved one at a time, each
//! would be lifted against the full denominator width of the blocks before it.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::clock;
use milp_exact::{dixon, integer, linear};

use crate::verify;
use crate::verify::primal::acc;

/// The border is worth splitting off once it holds one in this many unknowns.
const MIN_BORDER_SHARE: usize = 8;

const NONE: u32 = u32::MAX;

/// Solves `B x = primal_rhs` and `B^T y = dual_rhs` over the rationals.
///
/// Returns the same exact values as [`linear::solve_pair_i64_scaled_with`], possibly over smaller
/// common denominators.
pub(super) fn solve_pair(
    k: usize,
    rows: &[Vec<(u32, i64)>],
    primal_rhs: &[num_bigint::BigInt],
    dual_rhs: &[num_bigint::BigInt],
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<dixon::ScaledPair> {
    let abort = abort.map(clock::CancelToken::as_atomic);
    if k == 0 || abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return None;
    }
    let split = Matrix::from_rows(k, rows)
        .and_then(|by_row| {
            let by_col = by_row.transposed()?;
            let border = Border::peel(&by_row, &by_col)?;
            Some((by_row, by_col, border))
        })
        .filter(|(_, _, border)| border.len().saturating_mul(MIN_BORDER_SHARE) >= k);
    let Some((by_row, by_col, border)) = split else {
        return lift_pair(k, rows, primal_rhs, dual_rhs, limit, abort);
    };

    let mut primal = Substitution::new(&by_row, primal_rhs, abort)?;
    let mut dual = Substitution::new(&by_col, dual_rhs, abort)?;
    for &(row, col) in &border.leading {
        primal.solve_one(row, col)?;
    }
    for &(row, col) in &border.trailing {
        dual.solve_one(col, row)?;
    }
    if !border.core_rows.is_empty() {
        let core = by_row.submatrix(&border.core_rows, &border.core_cols)?;
        let (x, y) = lift_pair(
            core.len(),
            &core,
            &primal.residuals(&border.core_rows)?,
            &dual.residuals(&border.core_cols)?,
            limit,
            abort,
        )?;
        primal.insert_core(&border.core_cols, x)?;
        dual.insert_core(&border.core_rows, y)?;
    }
    for &(row, col) in border.trailing.iter().rev() {
        primal.solve_one(row, col)?;
    }
    for &(row, col) in border.leading.iter().rev() {
        dual.solve_one(col, row)?;
    }
    Some((primal.finish()?, dual.finish()?))
}

fn lift_pair(
    k: usize,
    rows: &[Vec<(u32, i64)>],
    primal_rhs: &[num_bigint::BigInt],
    dual_rhs: &[num_bigint::BigInt],
    limit: linear::Limit,
    abort: Option<&AtomicBool>,
) -> Option<dixon::ScaledPair> {
    let (mut primal, mut dual) = linear::solve_pair_i64_scaled_with(
        k,
        rows,
        primal_rhs,
        dual_rhs,
        linear::DixonPolicy::AlwaysFirst,
        limit,
        abort,
    )?
    .solution;
    verify::normalize_positive_den(&mut primal.0, &mut primal.1);
    verify::normalize_positive_den(&mut dual.0, &mut dual.1);
    Some((primal, dual))
}

/// Compressed sparse rows without explicit zeros.
struct Matrix {
    starts: Vec<usize>,
    entries: Vec<(u32, i64)>,
}

impl Matrix {
    /// Flattens a `k`-square matrix, or returns `None` when `rows` is not one.
    fn from_rows(k: usize, rows: &[Vec<(u32, i64)>]) -> Option<Self> {
        if rows.len() != k || k >= NONE as usize {
            return None;
        }
        let mut starts = Vec::with_capacity(k + 1);
        let mut entries = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        starts.push(0);
        for row in rows {
            for &(col, coeff) in row {
                if col as usize >= k {
                    return None;
                }
                if coeff != 0 {
                    entries.push((col, coeff));
                }
            }
            starts.push(entries.len());
        }
        Some(Self { starts, entries })
    }

    fn transposed(&self) -> Option<Self> {
        let k = self.len();
        let mut starts = vec![0_usize; k + 1];
        for &(col, _) in &self.entries {
            *starts.get_mut(col as usize + 1)? += 1;
        }
        let mut total = 0;
        for slot in &mut starts {
            total += *slot;
            *slot = total;
        }
        let mut next = starts.clone();
        let mut entries = vec![(0, 0); self.entries.len()];
        for r in 0..u32::try_from(k).ok()? {
            for &(col, coeff) in self.row(r) {
                let at = next.get_mut(col as usize)?;
                *entries.get_mut(*at)? = (r, coeff);
                *at += 1;
            }
        }
        Some(Self { starts, entries })
    }

    fn len(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// Entries of row `r` (empty when out of range).
    fn row(&self, r: u32) -> &[(u32, i64)] {
        let r = r as usize;
        match (self.starts.get(r), self.starts.get(r + 1)) {
            (Some(&lo), Some(&hi)) => self.entries.get(lo..hi).unwrap_or(&[]),
            _ => &[],
        }
    }

    /// Restricts to `rows` and `cols`, renumbering columns by their position in `cols`.
    fn submatrix(&self, rows: &[u32], cols: &[u32]) -> Option<Vec<Vec<(u32, i64)>>> {
        let mut local = vec![NONE; self.len()];
        for (i, &col) in cols.iter().enumerate() {
            *local.get_mut(col as usize)? = u32::try_from(i).ok()?;
        }
        rows.iter()
            .map(|&row| {
                let mut terms = Vec::new();
                for &(col, coeff) in self.row(row) {
                    let slot = *local.get(col as usize)?;
                    if slot != NONE {
                        terms.push((slot, coeff));
                    }
                }
                Some(terms)
            })
            .collect()
    }
}

/// Triangular border `(row, col)` pivots around the core of a square matrix.
///
/// Each leading row meets only its own and earlier leading columns; each trailing column meets
/// only its own and earlier trailing rows.
struct Border {
    leading: Vec<(u32, u32)>,
    trailing: Vec<(u32, u32)>,
    core_rows: Vec<u32>,
    core_cols: Vec<u32>,
}

impl Border {
    /// Peels singletons in canonical index order. Repeated entries of one position never form a
    /// singleton, so every pivot is a single non-zero coefficient.
    fn peel(by_row: &Matrix, by_col: &Matrix) -> Option<Self> {
        let k = u32::try_from(by_row.len()).ok()?;
        let mut open_rows = vec![true; by_row.len()];
        let mut open_cols = vec![true; by_row.len()];
        let leading = peel_singletons(by_row, by_col, &mut open_rows, &mut open_cols)?;
        let mut trailing = peel_singletons(by_col, by_row, &mut open_cols, &mut open_rows)?;
        for pivot in &mut trailing {
            *pivot = (pivot.1, pivot.0);
        }
        let still_open = |open: &[bool]| -> Vec<u32> {
            (0..k)
                .zip(open)
                .filter_map(|(i, &o)| o.then_some(i))
                .collect()
        };
        Some(Self {
            leading,
            trailing,
            core_rows: still_open(&open_rows),
            core_cols: still_open(&open_cols),
        })
    }

    fn len(&self) -> usize {
        self.leading.len() + self.trailing.len()
    }
}

/// Repeatedly removes rows of `lines` with one open column, together with that column.
fn peel_singletons(
    lines: &Matrix,
    crossing: &Matrix,
    open_lines: &mut [bool],
    open_cross: &mut [bool],
) -> Option<Vec<(u32, u32)>> {
    let mut counts = Vec::with_capacity(lines.len());
    let mut queue = VecDeque::new();
    for line in 0..u32::try_from(lines.len()).ok()? {
        let count = if *open_lines.get(line as usize)? {
            let open = lines.row(line).iter().filter(|e| is_open(open_cross, e.0));
            open.count()
        } else {
            0
        };
        counts.push(count);
        if count == 1 {
            queue.push_back(line);
        }
    }
    let mut pivots = Vec::new();
    while let Some(line) = queue.pop_front() {
        // A line whose last column went to another pivot is empty: structurally singular.
        let &(cross, _) = lines.row(line).iter().find(|e| is_open(open_cross, e.0))?;
        *open_lines.get_mut(line as usize)? = false;
        *open_cross.get_mut(cross as usize)? = false;
        pivots.push((line, cross));
        for &(other, _) in crossing.row(cross) {
            let count = counts.get_mut(other as usize)?;
            if is_open(open_lines, other) {
                *count = count.checked_sub(1)?;
                if *count == 1 {
                    queue.push_back(other);
                }
            }
        }
    }
    Some(pivots)
}

fn is_open(open: &[bool], index: u32) -> bool {
    open.get(index as usize).copied().unwrap_or(false)
}

/// Exact forward substitution over one growing common denominator.
///
/// The denominator only ever grows by a factor `own`, recorded in `growth`. A numerator stored
/// when `growth` had `epoch` entries is rescaled by the later factors once it is next read.
struct Substitution<'a> {
    matrix: &'a Matrix,
    rhs: &'a [num_bigint::BigInt],
    abort: Option<&'a AtomicBool>,
    nums: Vec<num_bigint::BigInt>,
    /// `growth` length each numerator is scaled to, or `NONE` while unsolved.
    epochs: Vec<u32>,
    den: num_bigint::BigInt,
    growth: Vec<num_bigint::BigInt>,
    /// Products of `growth[epoch..]` for the current `growth`.
    ratios: BTreeMap<u32, num_bigint::BigInt>,
    sum: acc::SplitAcc,
}

/// `rhs - (solved terms)` of one equation over the common denominator.
struct Residual {
    value: num_bigint::BigInt,
    /// Number of unsolved terms and the coefficient of the last one.
    unsolved: (usize, i64),
}

impl<'a> Substitution<'a> {
    fn new(
        matrix: &'a Matrix,
        rhs: &'a [num_bigint::BigInt],
        abort: Option<&'a AtomicBool>,
    ) -> Option<Self> {
        let k = matrix.len();
        (rhs.len() == k).then(|| Self {
            matrix,
            rhs,
            abort,
            nums: vec![num_bigint::BigInt::zero(); k],
            epochs: vec![NONE; k],
            den: num_bigint::BigInt::one(),
            growth: Vec::new(),
            ratios: BTreeMap::new(),
            sum: acc::SplitAcc::new(),
        })
    }

    /// Solves equation `row` for `unknown`, its only unsolved term.
    fn solve_one(&mut self, row: u32, unknown: u32) -> Option<()> {
        let Residual { value, unsolved } = self.residual(row)?;
        let (1, pivot) = unsolved else {
            return None;
        };
        let pivot_abs = pivot.unsigned_abs();
        let quotient = if pivot_abs == 1 || value.is_zero() {
            value
        } else {
            let rem = (value.magnitude() % pivot_abs).to_u64()?;
            let shared = integer::gcd_u128(u128::from(rem), u128::from(pivot_abs)).to_u64()?;
            self.grow(num_bigint::BigInt::from(pivot_abs.checked_div(shared)?));
            if shared == 1 { value } else { value / shared }
        };
        self.store(unknown, if pivot < 0 { -quotient } else { quotient })
    }

    fn residuals(&mut self, rows: &[u32]) -> Option<Vec<num_bigint::BigInt>> {
        rows.iter()
            .map(|&row| Some(self.residual(row)?.value))
            .collect()
    }

    fn residual(&mut self, row: u32) -> Option<Residual> {
        if self.abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return None;
        }
        self.sum.clear();
        let mut unsolved = (0, 0);
        for &(unknown, coeff) in self.matrix.row(row) {
            if *self.epochs.get(unknown as usize)? == NONE {
                unsolved = (unsolved.0 + 1, coeff);
                continue;
            }
            self.rescale(unknown)?;
            let num = self.nums.get(unknown as usize)?;
            self.sum.add_mul_bigint_i64(num, coeff);
        }
        let rhs = self.rhs.get(row as usize)?;
        let value = if rhs.is_zero() {
            -self.sum.to_bigint()
        } else {
            rhs * &self.den - self.sum.to_bigint()
        };
        Some(Residual { value, unsolved })
    }

    /// Inserts core values solved against [`Self::residuals`], hence over `den` times their own
    /// denominator.
    fn insert_core(&mut self, unknowns: &[u32], core: dixon::ScaledSolution) -> Option<()> {
        let (nums, own) = core;
        if nums.len() != unknowns.len() || own.is_zero() {
            return None;
        }
        self.grow(own);
        for (&unknown, num) in unknowns.iter().zip(nums) {
            self.store(unknown, num)?;
        }
        Some(())
    }

    fn store(&mut self, unknown: u32, num: num_bigint::BigInt) -> Option<()> {
        *self.nums.get_mut(unknown as usize)? = num;
        *self.epochs.get_mut(unknown as usize)? = self.epoch()?;
        Some(())
    }

    fn epoch(&self) -> Option<u32> {
        u32::try_from(self.growth.len()).ok().filter(|&e| e != NONE)
    }

    fn grow(&mut self, own: num_bigint::BigInt) {
        if !own.is_one() {
            self.den *= &own;
            self.growth.push(own);
            self.ratios.clear();
        }
    }

    /// Brings the numerator of a solved `unknown` up to the current denominator.
    fn rescale(&mut self, unknown: u32) -> Option<()> {
        let now = self.epoch()?;
        let epoch = self.epochs.get_mut(unknown as usize)?;
        let from = std::mem::replace(epoch, now);
        let num = self.nums.get_mut(unknown as usize)?;
        if from == now || num.is_zero() {
            return Some(());
        }
        let later = self.growth.get(from as usize..)?;
        *num *= &*self.ratios.entry(from).or_insert_with(|| product(later));
        Some(())
    }

    /// Rescales every numerator to the final denominator, newest epoch first.
    fn finish(mut self) -> Option<dixon::ScaledSolution> {
        if self.epochs.contains(&NONE) {
            return None;
        }
        let mut order: Vec<usize> = (0..self.nums.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.epochs.get(i).copied()));
        let mut ratio = num_bigint::BigInt::one();
        let mut at = self.growth.len();
        for i in order {
            let epoch = *self.epochs.get(i)? as usize;
            if epoch < at {
                ratio *= product(self.growth.get(epoch..at)?);
                at = epoch;
            }
            let num = self.nums.get_mut(i)?;
            if at < self.growth.len() && !num.is_zero() {
                *num *= &ratio;
            }
        }
        Some((self.nums, self.den))
    }
}

/// Balanced product of `factors`.
fn product(factors: &[num_bigint::BigInt]) -> num_bigint::BigInt {
    match factors {
        [] => num_bigint::BigInt::one(),
        [one] => one.clone(),
        _ => {
            let (lo, hi) = factors.split_at(factors.len() / 2);
            product(lo) * product(hi)
        }
    }
}
