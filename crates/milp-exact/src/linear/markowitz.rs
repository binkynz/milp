//! Sparse Markowitz Gaussian elimination fallback over exact [`num_rational::BigRational`] arithmetic.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::AtomicBool;

use num_traits::Zero as _;

pub(super) fn solve_markowitz(
    equations: Vec<super::RationalEquation>,
    limit: super::Limit,
    abort: Option<&AtomicBool>,
) -> Option<(BTreeMap<usize, num_rational::BigRational>, u64)> {
    let mut col_keys = Vec::new();
    for (terms, _) in &equations {
        for (&col, val) in terms {
            if !val.is_zero() {
                col_keys.push(col);
            }
        }
    }
    col_keys.sort_unstable();
    col_keys.dedup();

    let mut dense_eqs = Vec::with_capacity(equations.len());
    for (terms, rhs) in equations {
        let mut dense_terms = Vec::with_capacity(terms.len());
        let mut k_idx = 0_usize;
        for (col, val) in terms {
            if val.is_zero() {
                continue;
            }
            while col_keys.get(k_idx).is_some_and(|&k| k < col) {
                k_idx += 1;
            }
            if col_keys.get(k_idx) != Some(&col) {
                return None;
            }
            dense_terms.push((k_idx, val));
        }
        dense_eqs.push(super::DenseEquation {
            terms: dense_terms,
            rhs,
        });
    }

    let (solved, spent) = solve_markowitz_dense(col_keys.len(), dense_eqs, limit, abort)?;
    let out: BTreeMap<usize, num_rational::BigRational> = col_keys
        .into_iter()
        .zip(solved)
        .filter_map(|(key, val)| val.map(|v| (key, v)))
        .collect();
    Some((out, spent))
}

struct MarkowitzState {
    rows: Vec<Option<super::DenseEquation>>,
    row_epoch: Vec<u64>,
    by_len: BinaryHeap<Reverse<(usize, usize, u64)>>,
    col_deg: Vec<usize>,
    col_rows: Vec<Vec<usize>>,
    merge_buf: Vec<(usize, num_rational::BigRational)>,
}

impl MarkowitzState {
    fn new(num_cols: usize, equations: Vec<super::DenseEquation>) -> MarkowitzState {
        let num_rows = equations.len();
        let rows: Vec<Option<super::DenseEquation>> = equations.into_iter().map(Some).collect();
        let row_epoch = vec![0_u64; num_rows];
        let mut by_len = BinaryHeap::with_capacity(num_rows);
        let mut col_deg = vec![0_usize; num_cols];
        let mut col_rows = vec![Vec::new(); num_cols];
        for (row_id, slot) in rows.iter().enumerate() {
            let Some(eq) = slot else {
                continue;
            };
            by_len.push(Reverse((eq.terms.len(), row_id, 0)));
            for &(col, _) in &eq.terms {
                if let Some(deg) = col_deg.get_mut(col) {
                    *deg += 1;
                }
                if let Some(list) = col_rows.get_mut(col) {
                    list.push(row_id);
                }
            }
        }

        MarkowitzState {
            rows,
            row_epoch,
            by_len,
            col_deg,
            col_rows,
            merge_buf: Vec::new(),
        }
    }

    fn eliminate_dependents(
        &mut self,
        unknown: usize,
        pivot_terms: &[(usize, num_rational::BigRational)],
        pivot_rhs: &num_rational::BigRational,
        dependents: &[usize],
        abort: Option<&AtomicBool>,
    ) -> Option<()> {
        for &dep_id in dependents {
            if super::is_aborted(abort) {
                return None;
            }
            let Some(slot) = self.rows.get_mut(dep_id) else {
                continue;
            };
            let Some(mut dep) = slot.take() else {
                continue;
            };
            let Ok(unk_idx) = dep.terms.binary_search_by_key(&unknown, |&(col, _)| col) else {
                *slot = Some(dep);
                continue;
            };
            let old_len = dep.terms.len();
            let factor = dep
                .terms
                .get(unk_idx)
                .map(|(_, val)| val.clone())
                .unwrap_or_else(num_rational::BigRational::zero);
            self.merge_buf.clear();

            {
                let mut dep_iter = dep
                    .terms
                    .drain(..)
                    .filter(|&(col, _)| col != unknown)
                    .peekable();
                let mut piv_iter = pivot_terms.iter().peekable();

                loop {
                    match (dep_iter.peek(), piv_iter.peek()) {
                        (Some(&(d_col, _)), Some(&&(p_col, _))) => {
                            if d_col < p_col {
                                if let Some(term) = dep_iter.next() {
                                    self.merge_buf.push(term);
                                }
                            } else if p_col < d_col {
                                if let Some((p_col, p_coeff)) = piv_iter.next() {
                                    let entry = -(&factor * p_coeff);
                                    if !entry.is_zero() {
                                        self.merge_buf.push((*p_col, entry));
                                        if let Some(deg) = self.col_deg.get_mut(*p_col) {
                                            *deg += 1;
                                        }
                                        if let Some(list) = self.col_rows.get_mut(*p_col) {
                                            list.push(dep_id);
                                        }
                                    }
                                }
                            } else if let (Some((d_col, d_val)), Some((_, p_coeff))) =
                                (dep_iter.next(), piv_iter.next())
                            {
                                let entry = d_val - &factor * p_coeff;
                                if !entry.is_zero() {
                                    self.merge_buf.push((d_col, entry));
                                } else if let Some(deg) = self.col_deg.get_mut(d_col) {
                                    *deg = deg.saturating_sub(1);
                                }
                            }
                        }
                        (Some(_), None) => {
                            self.merge_buf.extend(dep_iter);
                            break;
                        }
                        (None, Some(_)) => {
                            for (p_col, p_coeff) in piv_iter {
                                let entry = -(&factor * p_coeff);
                                if !entry.is_zero() {
                                    self.merge_buf.push((*p_col, entry));
                                    if let Some(deg) = self.col_deg.get_mut(*p_col) {
                                        *deg += 1;
                                    }
                                    if let Some(list) = self.col_rows.get_mut(*p_col) {
                                        list.push(dep_id);
                                    }
                                }
                            }
                            break;
                        }
                        (None, None) => break,
                    }
                }
            }

            std::mem::swap(&mut dep.terms, &mut self.merge_buf);
            self.merge_buf.clear();
            dep.rhs -= factor * pivot_rhs;
            let new_len = dep.terms.len();
            if new_len != old_len
                && let Some(epoch) = self.row_epoch.get_mut(dep_id)
            {
                *epoch = epoch.wrapping_add(1);
                self.by_len.push(Reverse((new_len, dep_id, *epoch)));
            }
            *slot = Some(dep);
        }

        Some(())
    }
}

pub(super) fn solve_markowitz_dense(
    num_cols: usize,
    equations: Vec<super::DenseEquation>,
    limit: super::Limit,
    abort: Option<&AtomicBool>,
) -> Option<(Vec<Option<num_rational::BigRational>>, u64)> {
    let mut spent = 0_u64;
    let mut state = MarkowitzState::new(num_cols, equations);

    let mut pivots: Vec<super::PivotRow> = Vec::new();
    while let Some(Reverse((_, row_id, epoch))) = state.by_len.pop() {
        if super::is_aborted(abort) {
            return None;
        }
        if state.row_epoch.get(row_id).copied() != Some(epoch) {
            continue;
        }
        let Some(eq) = state.rows.get_mut(row_id).and_then(Option::take) else {
            continue;
        };
        for &(col, _) in &eq.terms {
            if let Some(deg) = state.col_deg.get_mut(col) {
                *deg = deg.saturating_sub(1);
            }
        }
        let Some((unknown, _)) = eq
            .terms
            .iter()
            .map(|&(col, _)| (col, state.col_deg.get(col).copied().unwrap_or(0)))
            .min_by_key(|&(col, deg)| (deg, col))
        else {
            if !eq.rhs.is_zero() {
                return None;
            }
            continue;
        };
        let piv_pos = eq
            .terms
            .binary_search_by_key(&unknown, |&(col, _)| col)
            .ok()?;
        let mut coefficient = num_rational::BigRational::zero();
        let mut normalized_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
        for (idx, (col, coeff)) in eq.terms.into_iter().enumerate() {
            if idx == piv_pos {
                coefficient = coeff;
            } else {
                normalized_terms.push((col, coeff));
            }
        }
        for (_, coeff) in &mut normalized_terms {
            *coeff = &*coeff / &coefficient;
        }
        let normalized_rhs = eq.rhs / &coefficient;
        let mut dependents = state
            .col_rows
            .get_mut(unknown)
            .map(std::mem::take)
            .unwrap_or_default();
        dependents.sort_unstable();
        dependents.dedup();

        if !dependents.is_empty() {
            let pivot_words = 2_u64.saturating_add(
                normalized_terms
                    .iter()
                    .map(|(_, coeff)| coeff)
                    .chain([&normalized_rhs])
                    .map(rational_words)
                    .fold(0_u64, u64::saturating_add),
            );
            for &dep_id in &dependents {
                if let Some(Some(dep)) = state.rows.get(dep_id)
                    && let Ok(idx) = dep.terms.binary_search_by_key(&unknown, |&(col, _)| col)
                    && let Some((_, factor)) = dep.terms.get(idx)
                {
                    spent =
                        spent.saturating_add(rational_words(factor).saturating_mul(pivot_words));
                }
            }
            if let super::Limit::Steps(cap) = limit
                && spent > cap
            {
                return None;
            }
            state.eliminate_dependents(
                unknown,
                &normalized_terms,
                &normalized_rhs,
                &dependents,
                abort,
            )?;
        }

        pivots.push(super::PivotRow {
            unknown,
            terms: normalized_terms,
            rhs: normalized_rhs,
        });
    }

    let solved = back_substitute_dense(num_cols, &pivots, abort)?;

    Some((solved, spent))
}

fn back_substitute_dense(
    num_cols: usize,
    pivots: &[super::PivotRow],
    abort: Option<&AtomicBool>,
) -> Option<Vec<Option<num_rational::BigRational>>> {
    let mut solved: Vec<Option<num_rational::BigRational>> = vec![None; num_cols];
    for pivot in pivots.iter().rev() {
        if super::is_aborted(abort) {
            return None;
        }
        let mut value = pivot.rhs.clone();
        for (other, coeff) in &pivot.terms {
            let known = solved.get(*other).and_then(Option::as_ref)?;
            value -= coeff * known;
        }
        let dst = solved.get_mut(pivot.unknown)?;
        *dst = Some(value);
    }
    Some(solved)
}

#[inline]
fn rational_words(value: &num_rational::BigRational) -> u64 {
    (value.numer().bits() / 64) + (value.denom().bits() / 64) + 2
}
