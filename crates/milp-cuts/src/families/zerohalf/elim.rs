//! Packed `u64` GF(2) min-slack elimination over screened parity rows.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::env as separate;

impl super::ParityRow {
    #[inline]
    fn has_col_bit(&self, word: usize, bit: u64) -> bool {
        self.col_words.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn cols_empty(&self) -> bool {
        self.col_words.iter().all(|&w| w == 0)
    }

    /// XORs `self` with `pivot` using `scratch_base_words`, returning `Some(col_empty)` when the
    /// combined row survives non-empty cancellation and slack pruning.
    fn try_xor_with(
        &mut self,
        pivot: &Self,
        init_slacks: &[f64],
        scratch_base_words: &mut Vec<u64>,
    ) -> Option<bool> {
        let mut overlaps = false;
        let mut base_count = 0_usize;
        if self.base_words.len() == pivot.base_words.len() {
            scratch_base_words.resize(self.base_words.len(), 0);
            for (dst, (&w1, &w2)) in scratch_base_words
                .iter_mut()
                .zip(self.base_words.iter().zip(pivot.base_words.iter()))
            {
                overlaps |= (w1 & w2) != 0;
                let xored = w1 ^ w2;
                base_count =
                    base_count.saturating_add(usize::try_from(xored.count_ones()).unwrap_or(0));
                *dst = xored;
            }
        } else {
            let words_len = self.base_words.len().max(pivot.base_words.len());
            scratch_base_words.clear();
            scratch_base_words.reserve(words_len);
            for w_idx in 0..words_len {
                let w1 = self.base_words.get(w_idx).copied().unwrap_or(0);
                let w2 = pivot.base_words.get(w_idx).copied().unwrap_or(0);
                overlaps |= (w1 & w2) != 0;
                let xored = w1 ^ w2;
                base_count =
                    base_count.saturating_add(usize::try_from(xored.count_ones()).unwrap_or(0));
                scratch_base_words.push(xored);
            }
        }
        if base_count == 0 {
            return None;
        }
        // When base subsets overlap, XOR cancels shared rows so exact combined slack must sum over
        // surviving `1`-bits in `init_slacks` rather than summing previous row slacks twice.
        let new_slack = if overlaps {
            xor_base_slack(scratch_base_words, init_slacks)
        } else {
            self.slack + pivot.slack
        };
        if !new_slack.is_finite() || new_slack >= super::SLACK_PRUNE_TOL {
            return None;
        }

        let mut col_empty = true;
        for (dst, &src) in self.col_words.iter_mut().zip(pivot.col_words.iter()) {
            *dst ^= src;
            col_empty &= *dst == 0;
        }
        std::mem::swap(&mut self.base_words, scratch_base_words);
        self.base_count = base_count;
        self.rhs_odd ^= pivot.rhs_odd;
        self.slack = new_slack;

        Some(col_empty)
    }

    fn extract_base_set(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.base_count);
        for (w_idx, &word_val) in self.base_words.iter().enumerate() {
            let mut w = word_val;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(w_idx.saturating_mul(64).saturating_add(tz));
                w &= w - 1;
            }
        }

        out
    }
}

fn xor_base_slack(base_words: &[u64], init_slacks: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (w_idx, &word) in base_words.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            let row_idx = w_idx.saturating_mul(64).saturating_add(bit);
            if let Some(&s) = init_slacks.get(row_idx) {
                sum += s;
            }
            rem &= rem - 1;
        }
    }

    sum
}

pub(super) fn eliminate_mod2(
    env: &separate::SeparationEnv<'_>,
    mut active_rows: Vec<super::ParityRow>,
    init_slacks: &[f64],
    num_odd_cols: usize,
    base_words_len: usize,
    work: &mut u64,
) -> Vec<(f64, Vec<usize>)> {
    let mut candidate_sets: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut seen_sets: BTreeSet<Vec<u64>> = BTreeSet::new();
    let mut scratch_base_words = Vec::with_capacity(base_words_len);
    let mut hit_indices: Vec<usize> = Vec::new();

    for (r_idx, row) in active_rows.iter().enumerate() {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        if r_idx.is_multiple_of(8) {
            *work = work.saturating_add(1);
        }
        if row.cols_empty()
            && row.rhs_odd
            && row.slack < super::SLACK_PRUNE_TOL
            && !seen_sets.contains(&row.base_words)
        {
            seen_sets.insert(row.base_words.clone());
            candidate_sets.push((row.slack, row.extract_base_set()));
        }
    }

    for col_slot in 0..num_odd_cols {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        let col_word = col_slot / 64;
        let col_bit = 1_u64 << (col_slot & 63);
        *work =
            work.saturating_add(u64::try_from(active_rows.len().div_ceil(8).max(1)).unwrap_or(1));
        hit_indices.clear();
        let mut pivot_pos: Option<usize> = None;
        for (idx, row) in active_rows.iter().enumerate() {
            if !row.has_col_bit(col_word, col_bit) {
                continue;
            }
            hit_indices.push(idx);
            let is_better = match pivot_pos.and_then(|best| active_rows.get(best)) {
                None => true,
                Some(best_row) => {
                    row.slack
                        .total_cmp(&best_row.slack)
                        .then_with(|| row.base_count.cmp(&best_row.base_count))
                        .then_with(|| row.base_words.cmp(&best_row.base_words))
                        == Ordering::Less
                }
            };
            if is_better {
                pivot_pos = Some(idx);
            }
        }
        let Some(pivot_pos) = pivot_pos else {
            continue;
        };
        if hit_indices.len() <= 1 {
            let _ = active_rows.swap_remove(pivot_pos);
            continue;
        }

        let last = active_rows.len().saturating_sub(1);
        let last_hit = hit_indices.last().copied() == Some(last);
        if last_hit {
            hit_indices.pop();
        }
        let pivot = active_rows.swap_remove(pivot_pos);
        let skip_pivot = !last_hit;
        for &row_idx in &hit_indices {
            if env.is_cancelled() || *work >= env.control.budget {
                break;
            }
            if skip_pivot && row_idx == pivot_pos {
                continue;
            }
            let Some(row) = active_rows.get_mut(row_idx) else {
                continue;
            };
            let xor_ops = u64::try_from(
                row.col_words
                    .len()
                    .saturating_add(row.base_words.len())
                    .max(1),
            )
            .unwrap_or(1);
            *work = work.saturating_add(xor_ops);
            let Some(col_empty) = row.try_xor_with(&pivot, init_slacks, &mut scratch_base_words)
            else {
                continue;
            };
            if col_empty && row.rhs_odd && !seen_sets.contains(&row.base_words) {
                seen_sets.insert(row.base_words.clone());
                candidate_sets.push((row.slack, row.extract_base_set()));
            }
        }
    }

    candidate_sets.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.len().cmp(&r.1.len()))
            .then_with(|| l.1.cmp(&r.1))
    });

    candidate_sets
}
