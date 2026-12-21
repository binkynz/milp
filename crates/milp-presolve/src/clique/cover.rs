//! Covering-clique search, operation metering, and threshold star-family records.

use milp_core::{clock, problem};
use milp_model::kernel;

use super::cover_index;

/// Covering-clique queries of one row against a clique table and its [`cover_index::CoverIndex`].
#[derive(Clone, Copy)]
pub(super) struct CoverSearch<'a> {
    pub(super) row_id: problem::constraint::Id,
    pub(super) cliques: &'a kernel::structure::CliqueTable,
    pub(super) index: &'a cover_index::CoverIndex,
}

/// Running best `(key, clique, target)`, ties going to the lower clique then target index.
#[derive(Default)]
pub(super) struct CoverBest(Option<(CoverKey, usize, u32)>);

impl CoverBest {
    pub(super) fn offer(&mut self, key: CoverKey, c_idx: usize, t_slot: u32) {
        if self.0.is_none_or(|(b, b_idx, b_slot)| {
            key > b || (key == b && (c_idx, t_slot) < (b_idx, b_slot))
        }) {
            self.0 = Some((key, c_idx, t_slot));
        }
    }
}

impl<'a> CoverSearch<'a> {
    /// Smallest-index best clique containing every term of `bin_terms` but not `target_slot`.
    pub(super) fn covering_clique(
        self,
        target_slot: u32,
        bin_terms: &[(u32, i64)],
        clock: &mut clock::DetClock,
    ) -> Option<usize> {
        if bin_terms.len() < 2 {
            return None;
        }
        let mut best = CoverBest::default();
        let lists: Vec<&[usize]> = bin_terms
            .iter()
            .map(|&(slot, _)| self.index.plain_of(slot))
            .collect();
        for c_idx in common_cliques(lists, clock) {
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id)
                || member_position(rec, target_slot).is_some()
                || cover_index::clique_cover_gap(rec, bin_terms, 0, clock) != Some(None)
            {
                continue;
            }
            best.offer(cover_key(rec, bin_terms.len(), 0), c_idx, target_slot);
        }

        // A cover holds at most one light term, so the family is heavy in one of any two.
        let mut meter = OpMeter::default();
        let slots = bin_terms.iter().map(|&(slot, _)| slot);
        let candidates = self
            .index
            .heavy_candidates(slots, 2, bin_terms.len(), &mut meter);
        let mut positions: Vec<Option<usize>> = Vec::with_capacity(bin_terms.len());
        for fid in candidates {
            meter.flush(clock);
            let Some(fam) = self.probe(fid, bin_terms, 0, &mut positions, &mut meter) else {
                continue;
            };
            let mut shape = FamilyShape::default();
            for &at in positions.iter().flatten() {
                shape.add(at, fam.cutoff);
            }
            let (exclude, cost) = self.index.position(target_slot, fid);
            meter.add(cost.saturating_add(fam.star_probes()));
            if let Some((_, c_idx)) = fam.cover(shape, exclude)
                && let Some(rec) = self.cliques.records().get(c_idx)
            {
                best.offer(cover_key(rec, bin_terms.len(), 0), c_idx, target_slot);
            }
        }
        meter.finish(clock);

        best.0.map(|(_, c_idx, _)| c_idx)
    }

    /// Best `(target, clique)` where the clique covers every term of `bin_terms` except `target`.
    ///
    /// Outside the star families, a cover of any target but the rarest term holds that term, so
    /// its cliques are probed for a single miss; covers of the rarest term are the cliques common
    /// to every other term. A covering family is heavy in one of the three terms with the fewest
    /// heavy families and answers each target positionally.
    pub(super) fn leave_one_out_cover(
        self,
        bin_terms: &[(u32, i64)],
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<(u32, usize)> {
        record_ops(clock, bin_terms.len());
        let mut best = CoverBest::default();
        if !self.plain_leave_one_out(bin_terms, &mut best, cancel, clock)
            || !self.family_leave_one_out(bin_terms, &mut best, cancel, clock)
        {
            return None;
        }
        best.0.map(|(_, c_idx, t_slot)| (t_slot, c_idx))
    }

    /// Plain-clique part of [`Self::leave_one_out_cover`]; `false` when stopped early.
    pub(super) fn plain_leave_one_out(
        self,
        bin_terms: &[(u32, i64)],
        best: &mut CoverBest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut rarest: Option<(usize, usize)> = None;
        let mut empty = 0_usize;
        for (pos, &(slot, _)) in bin_terms.iter().enumerate() {
            let cnt = self.index.plain_of(slot).len();
            empty = empty.saturating_add(usize::from(cnt == 0));
            if rarest.is_none_or(|(_, best)| cnt < best) {
                rarest = Some((pos, cnt));
            }
        }
        let Some((r_pos, r_cnt)) = rarest else {
            return true;
        };
        let Some(&(r_slot, r_coeff)) = bin_terms.get(r_pos) else {
            return true;
        };
        // A cover misses one term, so a clique-free term must be the target.
        if empty > usize::from(r_cnt == 0) {
            return true;
        }
        let min_len = bin_terms.len().saturating_sub(1);
        for &c_idx in self.index.plain_of(r_slot) {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return false;
            }
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id) || rec.members.len() < min_len {
                continue;
            }
            if let Some(Some(pos)) = cover_index::clique_cover_gap(rec, bin_terms, 1, clock)
                && let Some(&(t_slot, a_x)) = bin_terms.get(pos)
            {
                best.offer(cover_key(rec, min_len, a_x.unsigned_abs()), c_idx, t_slot);
            }
        }

        let lists: Vec<&[usize]> = bin_terms
            .iter()
            .filter(|&&(slot, _)| slot != r_slot)
            .map(|&(slot, _)| self.index.plain_of(slot))
            .collect();
        for c_idx in common_cliques(lists, clock) {
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id)
                || cover_index::clique_cover_gap(rec, bin_terms, 1, clock) != Some(Some(r_pos))
            {
                continue;
            }
            best.offer(
                cover_key(rec, min_len, r_coeff.unsigned_abs()),
                c_idx,
                r_slot,
            );
        }
        true
    }

    /// Star-family part of [`Self::leave_one_out_cover`]; `false` when stopped early.
    pub(super) fn family_leave_one_out(
        self,
        bin_terms: &[(u32, i64)],
        best: &mut CoverBest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        let min_len = bin_terms.len().saturating_sub(1);
        // A cover misses one term and holds at most one light one, so the family is heavy in
        // one of any three terms.
        let mut meter = OpMeter::default();
        let slots = bin_terms.iter().map(|&(slot, _)| slot);
        let candidates = self.index.heavy_candidates(slots, 3, min_len, &mut meter);
        let mut positions: Vec<Option<usize>> = Vec::with_capacity(bin_terms.len());
        for fid in candidates {
            meter.flush(clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return false;
            }
            let Some(fam) = self.probe(fid, bin_terms, 1, &mut positions, &mut meter) else {
                continue;
            };
            let mut shape = FamilyShape::default();
            for &at in positions.iter().flatten() {
                shape.add(at, fam.cutoff);
            }
            let mut offer = |t_pos: usize, cover: Option<(usize, usize)>| {
                if let Some((_, c_idx)) = cover
                    && let Some(rec) = self.cliques.records().get(c_idx)
                    && let Some(&(t_slot, a_t)) = bin_terms.get(t_pos)
                {
                    best.offer(cover_key(rec, min_len, a_t.unsigned_abs()), c_idx, t_slot);
                }
            };
            if let Some(t_pos) = positions.iter().position(Option::is_none) {
                meter.add(fam.star_probes());
                offer(t_pos, fam.cover(shape, None));
            } else if shape.tails <= 2 {
                meter.add(positions.len().saturating_mul(fam.star_probes()));
                for (t_pos, &at) in positions.iter().enumerate() {
                    if let Some(at) = at {
                        offer(t_pos, fam.cover(shape.without(at, fam.cutoff), Some(at)));
                    }
                }
            }
        }
        meter.finish(clock);
        true
    }

    /// Positions of `bin_terms` in family `fid`, unless the family is supported by this row or
    /// misses more than `max_missing` terms.
    pub(super) fn probe(
        self,
        fid: u32,
        bin_terms: &[(u32, i64)],
        max_missing: usize,
        positions: &mut Vec<Option<usize>>,
        meter: &mut OpMeter,
    ) -> Option<&'a StarFamily> {
        meter.add(1);
        let fam = self.index.families.get(usize::try_from(fid).ok()?)?;
        if fam.support == Some(self.row_id) {
            return None;
        }
        positions.clear();
        let mut misses = 0_usize;
        for &(slot, _) in bin_terms {
            let (at, cost) = self.index.position(slot, fid);
            meter.add(cost);
            if at.is_none() {
                misses = misses.saturating_add(1);
                if misses > max_missing {
                    return None;
                }
            }
            positions.push(at);
        }
        Some(fam)
    }
}

/// Elementary operations charged to detection work in whole units of eight, carrying the
/// remainder so that many small steps are not each rounded up.
#[derive(Default)]
pub(super) struct OpMeter(usize);

impl OpMeter {
    pub(super) fn add(&mut self, ops: usize) {
        self.0 = self.0.saturating_add(ops);
    }

    pub(super) fn flush(&mut self, clock: &mut clock::DetClock) {
        let units = self.0 / 8;
        if units > 0 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(units).unwrap_or(u64::MAX),
            );
            self.0 %= 8;
        }
    }

    /// Charges the remainder, rounded up.
    pub(super) fn finish(self, clock: &mut clock::DetClock) {
        if self.0 > 0 {
            record_ops(clock, self.0);
        }
    }
}

/// Charges `ops` elementary operations to detection work, at the rate of a row scan.
pub(super) fn record_ops(clock: &mut clock::DetClock, ops: usize) {
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(ops.div_ceil(8)).unwrap_or(u64::MAX).max(1),
    );
}

/// Cover preference: exactly-one, exact size, fewer members, row-backed, then target weight.
pub(super) type CoverKey = (bool, bool, usize, bool, u64);

pub(super) fn cover_key(
    rec: &kernel::structure::CliqueRecord,
    covered: usize,
    weight: u64,
) -> CoverKey {
    (
        rec.sense == kernel::structure::CliqueSense::ExactlyOne,
        rec.members.len() == covered,
        usize::MAX.saturating_sub(rec.members.len()),
        rec.support.is_some(),
        weight,
    )
}

/// Cliques common to every sorted incidence list of `lists`: the lists are intersected from the
/// shortest, each step charging the cheaper of a merge and a binary search per survivor.
pub(super) fn common_cliques(mut lists: Vec<&[usize]>, clock: &mut clock::DetClock) -> Vec<usize> {
    lists.sort_by_key(|list| list.len());
    record_ops(clock, lists.len().saturating_mul(ceil_log2(lists.len())));
    let mut iter = lists.into_iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    let mut common: Vec<usize> = first.to_vec();
    for list in iter {
        if common.is_empty() {
            break;
        }
        let search = common.len().saturating_mul(ceil_log2(list.len()));
        let merge = common.len().saturating_add(list.len());
        record_ops(clock, search.min(merge));
        if search < merge {
            common.retain(|c| list.binary_search(c).is_ok());
        } else {
            let mut rest = list.iter().peekable();
            common.retain(|&c| {
                while rest.next_if(|&&x| x < c).is_some() {}
                rest.peek() == Some(&&c)
            });
        }
    }
    common
}

/// `ceil(log2(n + 1))`, the probes of one binary search over `n` items.
pub(super) fn ceil_log2(n: usize) -> usize {
    usize::try_from(usize::BITS.saturating_sub(n.leading_zeros())).unwrap_or(usize::MAX)
}

/// Position of column `slot` among the sorted members of `rec`.
pub(super) fn member_position(rec: &kernel::structure::CliqueRecord, slot: u32) -> Option<usize> {
    rec.members
        .binary_search_by_key(&slot, |m| m.column.get())
        .ok()
}

/// Kept clique of a knapsack row's star family.
#[derive(Clone, Copy)]
pub(super) enum FamilyMember {
    /// The pairwise conflicting heaviest items.
    Primary,
    /// The star of tail offset `j`.
    Star(usize),
}

/// Family owning a raw clique.
#[derive(Clone, Copy)]
pub(super) struct FamilyTag {
    pub(super) family: u32,
    pub(super) member: FamilyMember,
}

/// Conflict structure of one knapsack row, a threshold graph.
///
/// Items are sorted by weight: items `0..=cutoff` pairwise conflict (the primary clique) and
/// tail item `cutoff + 1 + j` conflicts with items `0..=reach[j]` (its star). `reach` is
/// non-increasing, so a cover query is a binary search rather than a scan of every star.
pub(super) struct StarFamily {
    pub(super) support: Option<problem::constraint::Id>,
    pub(super) cutoff: usize,
    pub(super) reach: Vec<usize>,
    /// Kept clique index of the primary clique and of each star.
    pub(super) primary: Option<usize>,
    pub(super) stars: Vec<Option<usize>>,
    pub(super) runs: Vec<StarRun>,
}

/// Maximal tail range ending at `end` with one reach (one star size), its second-lowest kept
/// clique, and the best kept star `(run, clique)` of this and earlier runs.
#[derive(Clone, Copy)]
pub(super) struct StarRun {
    pub(super) end: usize,
    pub(super) size: usize,
    pub(super) second: Option<usize>,
    pub(super) upto: Option<(usize, usize)>,
}

/// Positions of a term set inside one family: the heaviest two at most `cutoff`, and the tail.
#[derive(Clone, Copy, Default)]
pub(super) struct FamilyShape {
    pub(super) top: Option<usize>,
    pub(super) next: Option<usize>,
    pub(super) tails: usize,
    pub(super) tail: Option<usize>,
    pub(super) other_tail: Option<usize>,
}

impl FamilyShape {
    pub(super) fn add(&mut self, pos: usize, cutoff: usize) {
        if pos > cutoff {
            self.tails = self.tails.saturating_add(1);
            self.other_tail = self.tail;
            self.tail = Some(pos);
        } else if self.top.is_none_or(|t| pos > t) {
            self.next = self.top;
            self.top = Some(pos);
        } else if self.next.is_none_or(|n| pos > n) {
            self.next = Some(pos);
        }
    }

    /// The shape without the term at `pos` (valid for one removal).
    pub(super) fn without(self, pos: usize, cutoff: usize) -> Self {
        let mut out = self;
        if pos > cutoff {
            out.tails = out.tails.saturating_sub(1);
            if out.tail == Some(pos) {
                out.tail = out.other_tail;
            }
            out.other_tail = None;
        } else if out.top == Some(pos) {
            out.top = out.next;
            out.next = None;
        } else if out.next == Some(pos) {
            out.next = None;
        }
        out
    }
}

impl StarFamily {
    /// Binary-search probes of one cover query.
    pub(super) fn star_probes(&self) -> usize {
        2_usize.saturating_mul(ceil_log2(self.reach.len()))
    }

    /// Tail offsets whose star holds every item up to `pos`: a prefix of the tail.
    pub(super) fn reach_end(&self, pos: usize) -> usize {
        self.reach.partition_point(|&r| r >= pos)
    }

    /// Runs ending at or before tail offset `end`.
    pub(super) fn runs_before(&self, end: usize) -> usize {
        self.runs.partition_point(|run| run.end <= end)
    }

    /// Best kept star `(size, clique)` over the run-aligned tail range `start..end`. Star size
    /// strictly falls from run to run, so the best of `..end` is it if it lies in the range.
    pub(super) fn best_in(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let (first, last) = (self.runs_before(start), self.runs_before(end));
        let (run, c_idx) = self.runs.get(last.checked_sub(1)?)?.upto?;
        (run >= first).then(|| Some((self.runs.get(run)?.size, c_idx)))?
    }

    /// Best kept star over tail offsets `..end` other than `skip`.
    pub(super) fn best_without(&self, end: usize, skip: usize) -> Option<(usize, usize)> {
        let best = self.best_in(0, end)?;
        let skipped = self.stars.get(skip).copied().flatten();
        if skip >= end || skipped != Some(best.1) {
            return Some(best);
        }
        let run = self.runs.partition_point(|r| r.end <= skip);
        let here = self.runs.get(run)?;
        if let Some(c_idx) = here.second {
            return Some((here.size, c_idx));
        }
        let (prev, c_idx) = self.runs.get(run.checked_sub(1)?)?.upto?;
        Some((self.runs.get(prev)?.size, c_idx))
    }

    /// Smallest, then lowest-index, kept clique `(size, clique)` holding every position of
    /// `shape` and not position `exclude`.
    pub(super) fn cover(
        &self,
        shape: FamilyShape,
        exclude: Option<usize>,
    ) -> Option<(usize, usize)> {
        let cutoff = self.cutoff;
        match (shape.tails, shape.tail) {
            (0, _) => {
                let top = shape.top?;
                let end = self.reach_end(top);
                let star = match exclude {
                    // Stars avoiding a heavy item `q` reach below it.
                    Some(q) if q <= cutoff => self.best_in(self.reach_end(q), end),
                    Some(q) => self.best_without(end, q.saturating_sub(cutoff).saturating_sub(1)),
                    None => self.best_in(0, end),
                };
                let primary = self
                    .primary
                    .filter(|_| exclude.is_none_or(|q| q > cutoff))
                    .map(|c_idx| (cutoff.saturating_add(1), c_idx));
                match (primary, star) {
                    (Some(p), Some(s)) => Some(p.min(s)),
                    (p, s) => p.or(s),
                }
            }
            // Tail items never conflict with each other, so only the one tail item's star can.
            (1, Some(t)) => {
                let j = t.checked_sub(cutoff)?.checked_sub(1)?;
                let reach = *self.reach.get(j)?;
                if shape.top.is_some_and(|p| p > reach)
                    || exclude.is_some_and(|q| q <= reach || q == t)
                {
                    return None;
                }
                Some((
                    reach.saturating_add(2),
                    self.stars.get(j).copied().flatten()?,
                ))
            }
            _ => None,
        }
    }
}
