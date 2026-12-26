//! Internal trail-sync cache, activity store, dirty queues, and pending work counters
//! owned by [`super::Propagation`].

use std::cmp::Reverse;
use std::collections::BTreeSet;

use milp_core::problem::column;
use milp_exact::number;

use crate::kernel::{model, trail};

#[derive(Clone, Debug)]
pub(super) struct ObjectiveCutoffCache {
    pub(super) level_slot: usize,
    pub(super) terms: Vec<model::CsrTerm>,
    pub(super) col_to_term: Vec<u32>,
    pub(super) act: super::RowActivity,
    /// Active non-fixed terms sorted by descending spread (`None` = infinite first, then `Reverse(sp > 0)`).
    pub(super) active_spreads: BTreeSet<(Option<Reverse<i128>>, u32)>,
    pub(super) coalesce_overflow: bool,
    pub(super) last_checked: Option<(number::Rational, bool)>,
    pub(super) obj_dirty: bool,
}

impl ObjectiveCutoffCache {
    pub(super) fn build(
        model: &model::Model,
        level_slot: usize,
        boxes_cache: &[trail::ColBox],
    ) -> Self {
        let Some(terms) = coalesce_objective_terms(model.level_terms(level_slot)) else {
            return Self {
                level_slot,
                terms: Vec::new(),
                col_to_term: Vec::new(),
                act: super::RowActivity::default(),
                active_spreads: BTreeSet::new(),
                coalesce_overflow: true,
                last_checked: None,
                obj_dirty: false,
            };
        };
        let act = super::RowActivity::compute(&terms, boxes_cache);
        let mut col_to_term = vec![u32::MAX; model.num_cols()];
        let mut spread_entries = Vec::with_capacity(terms.len());
        for (idx, term) in terms.iter().enumerate() {
            if let (Ok(idx_u32), Some(slot_cell)) =
                (u32::try_from(idx), col_to_term.get_mut(term.column.slot()))
                && idx_u32 != u32::MAX
            {
                *slot_cell = idx_u32;
                if let Some(&cbox) = boxes_cache.get(term.column.slot()) {
                    let sp = super::activity::term_spread(term.coeff, cbox);
                    if sp != Some(0) {
                        spread_entries.push((sp.map(Reverse), idx_u32));
                    }
                }
            }
        }
        let active_spreads: BTreeSet<(Option<Reverse<i128>>, u32)> =
            spread_entries.into_iter().collect();

        Self {
            level_slot,
            terms,
            col_to_term,
            act,
            active_spreads,
            coalesce_overflow: false,
            last_checked: None,
            obj_dirty: true,
        }
    }

    /// Whether nothing moved since the last full check against `(cutoff, prune_ties)`.
    pub(super) fn is_clean(&self, cutoff: &number::Rational, prune_ties: bool) -> bool {
        !self.obj_dirty
            && self
                .last_checked
                .as_ref()
                .is_some_and(|(prev_cut, prev_ties)| prev_cut == cutoff && *prev_ties == prune_ties)
    }

    /// Terms whose spread exceeds the slack left below `rhs`, widest first, or `None` when the
    /// activity rules every tightening out.
    pub(super) fn tightenable_terms(&self, rhs: i128) -> Option<Vec<usize>> {
        let act = self.act;
        let slack = rhs.checked_sub(act.min_finite);
        let exceeds_slack = |spread: Option<Reverse<i128>>| {
            spread.is_none_or(|Reverse(sp)| slack.is_some_and(|gap| sp > gap))
        };
        if act.free_min > 1 || (act.free_max == 0 && act.max_finite <= rhs) {
            return None;
        }
        if act.free_min == 0
            && !self
                .active_spreads
                .first()
                .is_some_and(|&(spread, _)| exceeds_slack(spread))
        {
            return None;
        }
        let terms = self
            .active_spreads
            .iter()
            .take_while(|&&(spread, _)| {
                if act.free_min == 1 {
                    spread.is_none()
                } else {
                    exceeds_slack(spread)
                }
            })
            .map(|&(_, term_idx)| usize::try_from(term_idx).unwrap_or(usize::MAX))
            .collect();
        Some(terms)
    }

    pub(super) fn update_term_spread(
        &mut self,
        term_idx: u32,
        coeff: i64,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
    ) {
        let old_sp = super::activity::term_spread(coeff, old_box);
        let new_sp = super::activity::term_spread(coeff, new_box);
        if old_sp == new_sp {
            return;
        }
        if old_sp != Some(0) {
            self.active_spreads.remove(&(old_sp.map(Reverse), term_idx));
        }
        if new_sp != Some(0) {
            self.active_spreads.insert((new_sp.map(Reverse), term_idx));
        }
    }
}

/// Two-level bitset priority queue yielding the smallest queued `usize` slot in `O(1)` amortized time.
///
/// Invariant: bit `b` of `summary[s]` is `1` iff `words[s * 64 + b] != 0`, `len` equals the exact
/// number of set bits across `words`, and `summary[..min_summary]` are all zero.
#[derive(Clone, Debug)]
pub(super) struct BitQueue {
    words: Vec<u64>,
    summary: Vec<u64>,
    len: usize,
    min_summary: usize,
}

impl BitQueue {
    pub(super) fn new_empty(slots: usize) -> Self {
        let num_words = slots.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        Self {
            words: vec![0; num_words],
            summary: vec![0; num_summary],
            len: 0,
            min_summary: num_summary,
        }
    }

    pub(super) fn fill_prefix(&mut self, slots: usize) {
        self.clear();
        if slots == 0 {
            return;
        }
        let needed_words = slots.div_ceil(64);
        let needed_summary = needed_words.div_ceil(64);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
        }
        if self.summary.len() < needed_summary {
            self.summary.resize(needed_summary, 0);
        }
        let full_words = slots / 64;
        let rem_bits = slots % 64;
        for w in self.words.get_mut(..full_words).unwrap_or_default() {
            *w = u64::MAX;
        }
        if rem_bits > 0
            && let Some(w) = self.words.get_mut(full_words)
        {
            *w = (1_u64 << rem_bits).wrapping_sub(1);
        }
        let full_sum = needed_words / 64;
        let rem_sum = needed_words % 64;
        for s in self.summary.get_mut(..full_sum).unwrap_or_default() {
            *s = u64::MAX;
        }
        if rem_sum > 0
            && let Some(s) = self.summary.get_mut(full_sum)
        {
            *s = (1_u64 << rem_sum).wrapping_sub(1);
        }
        self.len = slots;
        self.min_summary = 0;
    }

    pub(super) const fn len(&self) -> usize {
        self.len
    }

    pub(super) fn clone_ops(&self) -> usize {
        self.words.len().saturating_add(self.summary.len())
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cold]
    fn grow_for_word(&mut self, word_idx: usize) {
        let new_words = word_idx.saturating_add(1);
        self.words.resize(new_words, 0);
        let new_summary = new_words.div_ceil(64);
        if self.summary.len() < new_summary {
            self.summary.resize(new_summary, 0);
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, slot: usize) {
        let word_idx = slot / 64;
        let bit_idx = slot % 64;
        if word_idx >= self.words.len() {
            self.grow_for_word(word_idx);
        }
        let Some(word) = self.words.get_mut(word_idx) else {
            return;
        };
        let mask = 1_u64 << bit_idx;
        let prev = *word;
        if (prev & mask) != 0 {
            return;
        }
        *word = prev | mask;
        self.len = self.len.saturating_add(1);
        if prev == 0 {
            let sum_idx = word_idx / 64;
            let sum_bit = word_idx % 64;
            if let Some(sum_cell) = self.summary.get_mut(sum_idx) {
                *sum_cell |= 1_u64 << sum_bit;
            }
            if sum_idx < self.min_summary {
                self.min_summary = sum_idx;
            }
        }
    }

    #[inline]
    pub(super) fn pop_first(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let (rel, sum_cell) = self
            .summary
            .get_mut(self.min_summary..)?
            .iter_mut()
            .enumerate()
            .find(|(_, w)| **w != 0)?;
        let sum_idx = self.min_summary.saturating_add(rel);
        self.min_summary = sum_idx;
        let sum_word = *sum_cell;
        let sum_bit = usize::from(u8::try_from(sum_word.trailing_zeros()).ok()?);
        let word_idx = sum_idx.saturating_mul(64).saturating_add(sum_bit);
        let word_cell = self.words.get_mut(word_idx)?;
        let word = *word_cell;
        debug_assert_ne!(word, 0);
        let bit_idx = usize::from(u8::try_from(word.trailing_zeros()).ok()?);
        let new_word = word & word.wrapping_sub(1);
        *word_cell = new_word;
        self.len = self.len.saturating_sub(1);
        if new_word == 0 {
            let next_sum = sum_word & !(1_u64 << sum_bit);
            *sum_cell = next_sum;
            if next_sum == 0 {
                self.min_summary = sum_idx.saturating_add(1);
            }
        }
        Some(word_idx.saturating_mul(64).saturating_add(bit_idx))
    }

    /// Unqueues `slot` if it is queued.
    pub(super) fn remove(&mut self, slot: usize) {
        let word_idx = slot / 64;
        let mask = 1_u64 << (slot % 64);
        let Some(word) = self.words.get_mut(word_idx) else {
            return;
        };
        if *word & mask == 0 {
            return;
        }
        *word &= !mask;
        self.len = self.len.saturating_sub(1);
        if *word == 0
            && let Some(sum_cell) = self.summary.get_mut(word_idx / 64)
        {
            *sum_cell &= !(1_u64 << (word_idx % 64));
        }
    }

    pub(super) fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        let min_sum = self.min_summary;
        if let Some(tail) = self.summary.get_mut(min_sum..) {
            for (rel, sum_cell) in tail.iter_mut().enumerate() {
                let mut sw = *sum_cell;
                if sw == 0 {
                    continue;
                }
                *sum_cell = 0;
                let base_word = min_sum.saturating_add(rel).saturating_mul(64);
                let Some(word_tail) = self.words.get_mut(base_word..) else {
                    continue;
                };
                while sw != 0 {
                    let bit = usize::from(u8::try_from(sw.trailing_zeros()).unwrap_or(0));
                    sw &= sw.wrapping_sub(1);
                    if let Some(w) = word_tail.get_mut(bit) {
                        *w = 0;
                    }
                }
            }
        }
        self.len = 0;
        self.min_summary = self.summary.len();
    }
}

impl PartialEq for BitQueue {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if self.len == 0 {
            return true;
        }
        if self.words.len() == other.words.len() {
            return self.words == other.words;
        }
        let max_words = self.words.len().max(other.words.len());
        (0..max_words).all(|i| {
            self.words.get(i).copied().unwrap_or(0) == other.words.get(i).copied().unwrap_or(0)
        })
    }
}

impl Eq for BitQueue {}

/// A cached column box replaced at or after trail position `tag`.
#[derive(Clone, Copy, Debug)]
pub(super) struct UndoEntry {
    pub(super) col: column::Id,
    pub(super) old_box: trail::ColBox,
    pub(super) tag: usize,
}

/// Synchronized column boxes, trail history cursor, and undo log for [`super::Propagation`].
#[derive(Clone, Debug)]
pub(super) struct TrailSyncCache {
    pub(super) boxes_cache: Vec<trail::ColBox>,
    pub(super) synced_trail_len: usize,
    /// Serial of trail entry `synced_trail_len - 1` when it was synchronized.
    pub(super) synced_serial: Option<trail::Serial>,
    /// Cached-box changes for rollback, each tagged with a trail position at or after the entry
    /// that caused it; tags never decrease along the log.
    pub(super) undo_log: Vec<UndoEntry>,
    /// Trail length the cache last matched with an empty log; a shrink below it sweeps.
    pub(super) log_base_len: usize,
}

/// Incrementally maintained constraint activities, objective cutoff cache, and clique watches.
#[derive(Clone, Debug)]
pub(super) struct ActivityStore {
    pub(super) linear_act: Vec<super::RowActivity>,
    /// Each linear row's reach; a row whose slack is at least this cannot tighten any term and
    /// is not scanned.
    pub(super) linear_reach: Vec<super::activity::RowReach>,
    pub(super) ind_act: Vec<super::RowActivity>,
    pub(super) card_act: Vec<super::CardActivity>,
    pub(super) objective_cache: Option<ObjectiveCutoffCache>,
    /// Two watched member positions per exactly-one clique index; hints only.
    pub(super) clique_watches: Vec<[usize; 2]>,
}

/// Two-level bitset dirty queues for linear rows, indicators, cardinalities, and structure columns.
#[derive(Clone, Debug)]
pub(super) struct DirtyQueues {
    pub(super) linear_queue: BitQueue,
    pub(super) ind_queue: BitQueue,
    pub(super) card_queue: BitQueue,
    pub(super) col_struct_queue: BitQueue,
}

/// Deferred setup, propagation, and scan operation counters drained onto `DetClock`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PendingWorkOps {
    pub(super) setup_ops: u64,
    pub(super) pending_propagation_ops: u64,
    pub(super) pending_scan_ops: u64,
}

fn coalesce_objective_terms(terms: &[model::CsrTerm]) -> Option<Vec<model::CsrTerm>> {
    let mut merged = terms.to_vec();
    merged.sort_by_key(|t| t.column);
    let mut out: Vec<model::CsrTerm> = Vec::with_capacity(merged.len());
    for term in merged {
        if term.coeff == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.column == term.column
        {
            last.coeff = last.coeff.checked_add(term.coeff)?;
            if last.coeff == 0 {
                let _ = out.pop();
            }
        } else {
            out.push(term);
        }
    }

    Some(out)
}
