//! Priority-ordered greedy cover construction and scoring for set-covering heuristics.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use milp_core::clock;

use super::cover_model;

#[derive(Clone, Copy)]
pub(super) struct GreedyCandidate {
    pub(super) unblocked: bool,
    pub(super) score: f64,
    pub(super) gain: i64,
    pub(super) orig_cost: f64,
    pub(super) col_idx: usize,
    pub(super) orig_slot: usize,
    pub(super) ver: u32,
}

impl GreedyCandidate {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.unblocked
            .cmp(&other.unblocked)
            .then_with(|| other.score.total_cmp(&self.score))
            .then_with(|| self.gain.cmp(&other.gain))
            .then_with(|| other.orig_cost.total_cmp(&self.orig_cost))
            .then_with(|| other.orig_slot.cmp(&self.orig_slot))
            .then_with(|| other.col_idx.cmp(&self.col_idx))
            .then_with(|| self.ver.cmp(&other.ver))
    }
}

impl PartialEq for GreedyCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_key(other) == Ordering::Equal
    }
}

impl Eq for GreedyCandidate {}

impl PartialOrd for GreedyCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GreedyCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_key(other)
    }
}

pub(super) fn greedy_score(rc: f64, weighted_gain: f64) -> f64 {
    let g = weighted_gain.max(1.0);
    if !rc.is_finite() {
        0.0
    } else if rc >= 0.0 {
        rc / g
    } else {
        rc * g
    }
}

#[derive(Clone)]
pub(super) struct CoverSolution {
    pub(super) selected: Vec<bool>,
    pub(super) cover_violations: usize,
    pub(super) pack_violations: usize,
    pub(super) orig_obj: f64,
}

pub(super) fn breaks_blocked_complement(
    model: &cover_model::CoverModel,
    col: usize,
    cov_sum: &[i128],
    unblocked_coverers: &[usize],
) -> bool {
    model.col_cover_rows.get(col).is_some_and(|adj| {
        adj.iter().any(|&occ| {
            if occ.sense_one {
                return false;
            }
            let r_rhs = i128::from(model.cover_rows.get(occ.row).map_or(0, |r| r.rhs));
            let cur_cs = cov_sum.get(occ.row).copied().unwrap_or(0);
            let next_cs = cur_cs.saturating_sub(i128::from(occ.weight));
            next_cs < r_rhs && unblocked_coverers.get(occ.row).copied().unwrap_or(0) == 0
        })
    })
}

pub(super) fn run_greedy_and_prune(
    model: &cover_model::CoverModel,
    rc: &[f64],
    row_weights: Option<&[f64]>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> CoverSolution {
    let init_ops: usize = model
        .cover_rows
        .iter()
        .map(|r| r.terms.len().max(1))
        .sum::<usize>()
        .saturating_mul(3)
        .saturating_add(model.cover_cols.len().saturating_mul(2))
        .saturating_add(model.pack_rows.len());
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(init_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    let mut cover = GreedyCover::new(model, rc, row_weights);
    while cover.uncovered_count > 0
        && !frame.is_expired()
        && !clock::CancelToken::any_cancelled(cancel)
    {
        let Some(chosen) = cover.pick_forced().or_else(|| cover.pick_best()) else {
            break;
        };
        let ops = cover.select(chosen);
        frame.record(clock::CounterFamily::Polish, ops);
    }
    cover.prune(frame);

    cover.into_solution()
}

/// Selection under construction with the row and column state that prices the next pick.
struct GreedyCover<'a> {
    model: &'a cover_model::CoverModel,
    rc: &'a [f64],
    row_weights: Option<&'a [f64]>,
    selected: Vec<bool>,
    /// Left-hand side of each cover row under the selection.
    cov_sum: Vec<i128>,
    /// What each cover row still misses.
    rem_def: Vec<i128>,
    uncovered_count: usize,
    rem_slack: Vec<i64>,
    /// Terms of each packing row, heaviest first, that no longer fit its slack.
    pack_cursor: Vec<usize>,
    /// Packing rows each column no longer fits.
    pack_blocked: Vec<u32>,
    /// Unselected, unblocked columns each cover row can still take.
    unblocked_coverers: Vec<usize>,
    /// Cover rows that came down to one such column.
    forced_queue: Vec<usize>,
    gain: Vec<i64>,
    weighted_gain: Vec<f64>,
    /// Heap entries of a column with an older version are stale.
    col_ver: Vec<u32>,
    heap: BinaryHeap<GreedyCandidate>,
}

impl<'a> GreedyCover<'a> {
    fn new(
        model: &'a cover_model::CoverModel,
        rc: &'a [f64],
        row_weights: Option<&'a [f64]>,
    ) -> Self {
        let n_cov = model.cover_cols.len();
        let cov_sum: Vec<i128> = model
            .cover_rows
            .iter()
            .map(cover_model::CoverRow::complemented_weight)
            .collect();
        let rem_def: Vec<i128> = model
            .cover_rows
            .iter()
            .zip(&cov_sum)
            .map(|(row, &sum)| i128::from(row.rhs).saturating_sub(sum).max(0))
            .collect();
        let mut cover = Self {
            model,
            rc,
            row_weights,
            selected: vec![false; n_cov],
            uncovered_count: rem_def.iter().filter(|&&def| def > 0).count(),
            cov_sum,
            rem_def,
            rem_slack: model.pack_rows.iter().map(|p| p.cap).collect(),
            pack_cursor: vec![0; model.pack_rows.len()],
            pack_blocked: vec![0; n_cov],
            unblocked_coverers: vec![0; model.cover_rows.len()],
            forced_queue: Vec::new(),
            gain: vec![0; n_cov],
            weighted_gain: vec![0.0; n_cov],
            col_ver: vec![0; n_cov],
            heap: BinaryHeap::with_capacity(n_cov),
        };
        for p_idx in 0..model.pack_rows.len() {
            while let Some(col) = cover.next_oversized(p_idx) {
                cover.block(col);
            }
        }
        cover.count_coverers();
        for col in 0..n_cov {
            cover.init_gain(col);
        }

        cover
    }

    fn count_coverers(&mut self) {
        for (r_idx, row) in self.model.cover_rows.iter().enumerate() {
            let count = row
                .terms
                .iter()
                .filter(|t| t.sense_one && self.is_unblocked(t.col))
                .count();
            if let Some(slot) = self.unblocked_coverers.get_mut(r_idx) {
                *slot = count;
            }
            if count == 1 && self.deficit(r_idx) > 0 {
                self.forced_queue.push(r_idx);
            }
        }
    }

    fn init_gain(&mut self, col: usize) {
        let mut gain = 0_i64;
        let mut weighted = 0.0_f64;
        for occ in self.model.cover_occurrences(col) {
            if !occ.sense_one {
                continue;
            }
            let covered = i128::from(occ.weight).min(self.deficit(occ.row));
            let contrib = i64::try_from(covered).unwrap_or(i64::MAX);
            gain = gain.saturating_add(contrib);
            weighted += (contrib as f64) * self.row_weight(occ.row);
        }
        if let Some(slot) = self.gain.get_mut(col) {
            *slot = gain;
        }
        if let Some(slot) = self.weighted_gain.get_mut(col) {
            *slot = weighted;
        }
        self.push_candidate(col, 0);
    }

    fn deficit(&self, row: usize) -> i128 {
        self.rem_def.get(row).copied().unwrap_or(0)
    }

    fn row_weight(&self, row: usize) -> f64 {
        self.row_weights
            .and_then(|w| w.get(row).copied())
            .unwrap_or(1.0)
    }

    fn is_selected(&self, col: usize) -> bool {
        self.selected.get(col).copied().unwrap_or(true)
    }

    fn is_unblocked(&self, col: usize) -> bool {
        self.pack_blocked.get(col).copied().unwrap_or(0) == 0
    }

    fn gain_of(&self, col: usize) -> i64 {
        self.gain.get(col).copied().unwrap_or(0)
    }

    /// Queues `col` with its current score unless it covers nothing.
    fn push_candidate(&mut self, col: usize, ver: u32) {
        let gain = self.gain_of(col);
        if gain <= 0 {
            return;
        }
        let Some(&orig_slot) = self.model.cover_cols.get(col) else {
            return;
        };
        let rc = self.rc.get(col).copied().unwrap_or(0.0);
        let weighted = self.weighted_gain.get(col).copied().unwrap_or(gain as f64);
        self.heap.push(GreedyCandidate {
            unblocked: self.is_unblocked(col),
            score: greedy_score(rc, weighted),
            gain,
            orig_cost: self.model.cost(col),
            col_idx: col,
            orig_slot,
            ver,
        });
    }

    /// Replaces the queued entry of `col` after its gain or blocking changed.
    fn requeue(&mut self, col: usize) {
        let Some(slot) = self.col_ver.get_mut(col) else {
            return;
        };
        *slot = slot.saturating_add(1);
        let ver = *slot;
        self.push_candidate(col, ver);
    }

    /// The last useful column of a row that has no other left.
    fn pick_forced(&mut self) -> Option<usize> {
        while let Some(row) = self.forced_queue.pop() {
            if self.deficit(row) <= 0 {
                continue;
            }
            let last = self.model.cover_rows.get(row).and_then(|spec| {
                spec.terms.iter().find(|t| {
                    t.sense_one
                        && !self.is_selected(t.col)
                        && self.is_unblocked(t.col)
                        && self.gain_of(t.col) > 0
                })
            });
            if let Some(term) = last {
                return Some(term.col);
            }
        }

        None
    }

    /// The best queued column, preferring one that leaves no row uncoverable.
    fn pick_best(&mut self) -> Option<usize> {
        let mut fallback: Option<usize> = None;
        while let Some(top) = self.heap.pop() {
            let col = top.col_idx;
            let is_current = self.col_ver.get(col) == Some(&top.ver);
            if !is_current || self.is_selected(col) || self.gain_of(col) <= 0 {
                continue;
            }
            if !breaks_blocked_complement(self.model, col, &self.cov_sum, &self.unblocked_coverers)
            {
                return Some(col);
            }
            fallback.get_or_insert(col);
        }

        fallback
    }

    /// Selects `chosen` and updates every row and column it touches. Returns the operations spent.
    fn select(&mut self, chosen: usize) -> u64 {
        let model = self.model;
        if let Some(on) = self.selected.get_mut(chosen) {
            *on = true;
        }
        if self.is_unblocked(chosen) {
            self.withdraw_coverer(chosen);
        }
        let mut ops = 1_u64;
        for &occ in model.cover_occurrences(chosen) {
            ops = ops.saturating_add(self.cover_row(occ));
        }
        for &(p_idx, weight) in model.pack_occurrences(chosen) {
            ops = ops.saturating_add(self.fill_pack_row(p_idx, weight));
        }

        ops
    }

    /// Takes `col` off the columns its rows can still count on.
    fn withdraw_coverer(&mut self, col: usize) {
        for occ in self.model.cover_occurrences(col) {
            if !occ.sense_one {
                continue;
            }
            let Some(left) = self.unblocked_coverers.get_mut(occ.row) else {
                continue;
            };
            *left = left.saturating_sub(1);
            if *left == 1 && self.deficit(occ.row) > 0 {
                self.forced_queue.push(occ.row);
            }
        }
    }

    /// Applies the selection of one of its columns to a cover row and to the gains of the others.
    fn cover_row(&mut self, occ: cover_model::CoverColOcc) -> u64 {
        let Some(spec) = self.model.cover_rows.get(occ.row) else {
            return 0;
        };
        let old_def = self.deficit(occ.row);
        let Some(sum) = self.cov_sum.get_mut(occ.row) else {
            return 0;
        };
        *sum = sum.saturating_add(occ.signed_weight());
        let new_def = i128::from(spec.rhs).saturating_sub(*sum).max(0);
        if old_def == new_def {
            return 0;
        }
        if let Some(slot) = self.rem_def.get_mut(occ.row) {
            *slot = new_def;
        }
        if old_def > 0 && new_def == 0 {
            self.uncovered_count = self.uncovered_count.saturating_sub(1);
        } else if old_def == 0 && new_def > 0 {
            self.uncovered_count = self.uncovered_count.saturating_add(1);
            if self.unblocked_coverers.get(occ.row) == Some(&1) {
                self.forced_queue.push(occ.row);
            }
        }

        let row_weight = self.row_weight(occ.row);
        for t in &spec.terms {
            if !t.sense_one || self.is_selected(t.col) {
                continue;
            }
            let weight = i128::from(t.weight);
            let delta = i64::try_from(weight.min(new_def).saturating_sub(weight.min(old_def)))
                .unwrap_or(i64::MAX);
            if delta != 0 {
                self.shift_gain(t.col, delta, row_weight);
            }
        }

        u64::try_from(spec.terms.len()).unwrap_or(1)
    }

    fn shift_gain(&mut self, col: usize, delta: i64, row_weight: f64) {
        if let Some(gain) = self.gain.get_mut(col) {
            *gain = gain.saturating_add(delta).max(0);
        }
        if let Some(weighted) = self.weighted_gain.get_mut(col) {
            *weighted = (*weighted + (delta as f64) * row_weight).max(0.0);
        }
        self.requeue(col);
    }

    /// The next term of a packing row heavier than its slack, passing the cursor over it.
    fn next_oversized(&mut self, p_idx: usize) -> Option<usize> {
        let slack = self.rem_slack.get(p_idx).copied()?;
        let cursor = self.pack_cursor.get_mut(p_idx)?;
        let &(col, weight) = self.model.pack_rows.get(p_idx)?.terms.get(*cursor)?;
        if weight <= slack {
            return None;
        }
        *cursor = cursor.saturating_add(1);

        Some(col)
    }

    /// Notes one more packing row that `col` does not fit. Returns `true` for the first one.
    fn block(&mut self, col: usize) -> bool {
        let Some(count) = self.pack_blocked.get_mut(col) else {
            return false;
        };
        *count = count.saturating_add(1);

        *count == 1
    }

    /// Takes `weight` off a packing row's slack and blocks the columns that no longer fit.
    fn fill_pack_row(&mut self, p_idx: usize, weight: i64) -> u64 {
        if let Some(slack) = self.rem_slack.get_mut(p_idx) {
            *slack = slack.saturating_sub(weight);
        }
        let mut ops = 0_u64;
        while let Some(other) = self.next_oversized(p_idx) {
            ops = ops.saturating_add(1);
            if !self.is_selected(other) && self.block(other) {
                self.withdraw_coverer(other);
                self.requeue(other);
            }
        }

        ops
    }

    /// Two-phase 1-drop redundancy pruning: first resolves violated packing and set-partitioning
    /// rows, then drops the other redundant selections, costliest first.
    fn prune(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let model = self.model;
        let mut chosen: Vec<usize> = (0..model.cover_cols.len())
            .filter(|&c| self.selected.get(c).copied().unwrap_or(false))
            .collect();
        if self.rem_slack.iter().any(|&s| s < 0) {
            chosen.sort_by(|&a, &b| {
                self.overfull_rows(b)
                    .cmp(&self.overfull_rows(a))
                    .then_with(|| model.cost(b).total_cmp(&model.cost(a)))
                    .then_with(|| b.cmp(&a))
            });
            for &col in &chosen {
                if frame.is_expired() {
                    break;
                }
                if self.overfull_rows(col) > 0 && self.is_redundant(col) {
                    self.deselect(col);
                }
            }
        }

        chosen.sort_by(|&a, &b| {
            model
                .cost(b)
                .total_cmp(&model.cost(a))
                .then_with(|| model.cover_cols.get(b).cmp(&model.cover_cols.get(a)))
        });
        for col in chosen {
            if frame.is_expired() {
                break;
            }
            if !self.selected.get(col).copied().unwrap_or(false) || model.cost(col) < 0.0 {
                continue;
            }
            if self.is_redundant(col) {
                self.deselect(col);
            }
            frame.record(
                clock::CounterFamily::Polish,
                u64::try_from(model.cover_occurrences(col).len().max(1)).unwrap_or(1),
            );
        }
    }

    fn overfull_rows(&self, col: usize) -> usize {
        self.model
            .pack_occurrences(col)
            .iter()
            .filter(|&&(p, _)| self.rem_slack.get(p).copied().unwrap_or(0) < 0)
            .count()
    }

    /// Whether every row stays covered without `col`.
    fn is_redundant(&self, col: usize) -> bool {
        self.model.cover_occurrences(col).iter().all(|occ| {
            let sum = self.cov_sum.get(occ.row).copied().unwrap_or(0);
            let rhs = self.model.cover_rows.get(occ.row).map_or(0, |r| r.rhs);
            !occ.sense_one || sum.saturating_sub(i128::from(occ.weight)) >= i128::from(rhs)
        })
    }

    fn deselect(&mut self, col: usize) {
        if let Some(on) = self.selected.get_mut(col) {
            *on = false;
        }
        for occ in self.model.cover_occurrences(col) {
            if let Some(sum) = self.cov_sum.get_mut(occ.row) {
                *sum = sum.saturating_sub(occ.signed_weight());
            }
        }
        for &(p_idx, weight) in self.model.pack_occurrences(col) {
            if let Some(slack) = self.rem_slack.get_mut(p_idx) {
                *slack = slack.saturating_add(weight);
            }
        }
    }

    fn into_solution(self) -> CoverSolution {
        let cover_violations = self
            .cov_sum
            .iter()
            .zip(&self.model.cover_rows)
            .filter(|&(&cs, r)| cs < i128::from(r.rhs))
            .count();
        let pack_violations = self.rem_slack.iter().filter(|&&s| s < 0).count();
        let orig_obj: f64 = self
            .selected
            .iter()
            .enumerate()
            .filter(|&(_, &on)| on)
            .map(|(c, _)| self.model.cost(c))
            .sum();

        CoverSolution {
            selected: self.selected,
            cover_violations,
            pack_violations,
            orig_obj,
        }
    }
}
