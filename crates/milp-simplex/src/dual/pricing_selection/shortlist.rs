//! Shortlist buffer and admission floor for linear-scan dual CHUZR.

use milp_core::index;

use super::scoring;
use crate::session;
use crate::sparse::scattered;
use crate::{counter, slot};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ShortlistFloor {
    pub(super) score: f64,
    // Smallest basic variable dropped at `score`; `None` requires strict `score > floor.score`.
    pub(super) var: Option<slot::Var>,
}

impl ShortlistFloor {
    #[inline]
    pub(super) fn zero() -> ShortlistFloor {
        ShortlistFloor {
            score: 0.0,
            var: None,
        }
    }

    #[inline]
    pub(super) fn admits(self, score: f64, var: slot::Var) -> bool {
        score > self.score || (score == self.score && self.var.is_some_and(|dv| var < dv))
    }

    #[inline]
    pub(super) fn raise(&mut self, score: f64, var: Option<slot::Var>) {
        if score > self.score {
            self.score = score;
            self.var = var;
        } else if score == self.score {
            self.var = match (self.var, var) {
                (None, _) | (_, None) => None,
                (Some(a), Some(b)) => Some(a.min(b)),
            };
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Shortlist {
    pub(super) entries: Vec<slot::Position>,
    pub(super) in_entries: index::Vec<slot::Position, bool>,
    pub(super) dirty: Vec<slot::Position>,
    pub(super) in_dirty: index::Vec<slot::Position, bool>,
    pub(super) kept: Vec<slot::Position>,
    pub(super) work_entries: Vec<slot::Position>,
    pub(super) work_dirty: Vec<slot::Position>,
    pub(super) top_k: Vec<(f64, slot::Var, slot::Position)>,
    pub(super) floor: Option<ShortlistFloor>,
}

impl PartialEq for Shortlist {
    fn eq(&self, other: &Shortlist) -> bool {
        self.entries == other.entries
            && self.in_entries == other.in_entries
            && self.dirty == other.dirty
            && self.in_dirty == other.in_dirty
            && self.floor == other.floor
    }
}

impl Shortlist {
    pub(super) const LIMIT: usize = 64;
    pub(super) const MAX_ENTRIES: usize = 256;
    const MIN_MAX_DIRTY: usize = 1024;
    pub(super) const MIN_LISTED: u64 = 256;
    pub(super) const SCORE_MIN: f64 = 1.0e-290;
    pub(super) const SKIP_FACTOR: f64 = 0.5;
    pub(super) const EVICT_SAFETY: f64 = 0.55;
    pub(super) const TIE_REL_EPS: f64 = 1.0e-12;

    // The entries a copy of the shortlist writes: its lists and per-row membership flags.
    pub(super) fn footprint(&self) -> u64 {
        counter::copied([
            self.entries.len(),
            self.in_entries.len(),
            self.dirty.len(),
            self.in_dirty.len(),
            self.kept.len(),
        ])
    }

    pub(super) fn new() -> Shortlist {
        Shortlist {
            entries: Vec::new(),
            in_entries: index::Vec::new(),
            dirty: Vec::new(),
            in_dirty: index::Vec::new(),
            kept: Vec::new(),
            work_entries: Vec::new(),
            work_dirty: Vec::new(),
            top_k: Vec::new(),
            floor: None,
        }
    }

    pub(super) fn ensure_allocated(&mut self, rows: u32) {
        if self.in_entries.count() < rows {
            self.in_entries.fill(rows, false);
        }
        if self.in_dirty.count() < rows {
            self.in_dirty.fill(rows, false);
        }
    }

    pub(super) fn clone_from(&mut self, source: &Shortlist) {
        self.entries.clone_from(&source.entries);
        self.in_entries.clone_from(&source.in_entries);
        self.dirty.clone_from(&source.dirty);
        self.in_dirty.clone_from(&source.in_dirty);
        self.kept.clear();
        self.work_entries.clear();
        self.work_dirty.clear();
        self.top_k.clear();
        self.floor = source.floor;
    }

    pub(super) fn append(&mut self) {
        if self.in_entries.count() > 0 {
            self.in_entries.push(false);
        }
        if self.in_dirty.count() > 0 {
            self.in_dirty.push(false);
        }
        self.clear();
    }

    pub(super) fn clear(&mut self) {
        for pos in self.entries.drain(..) {
            if let Some(flag) = self.in_entries.get_mut(pos) {
                *flag = false;
            }
        }
        for pos in self.dirty.drain(..) {
            if let Some(flag) = self.in_dirty.get_mut(pos) {
                *flag = false;
            }
        }
        self.floor = None;
    }

    pub(super) fn is_active(&self, listed: u64) -> bool {
        let max_dirty =
            Shortlist::MIN_MAX_DIRTY.max(usize::try_from(listed / 2).unwrap_or(usize::MAX));
        self.floor.is_some()
            && self.entries.len() <= Shortlist::MAX_ENTRIES
            && self.dirty.len() <= max_dirty
    }

    #[inline]
    pub(super) fn mark(&mut self, position: slot::Position) {
        if self.floor.is_none() {
            return;
        }
        if let Some(flag) = self.in_dirty.get_mut(position)
            && !*flag
        {
            *flag = true;
            self.dirty.push(position);
        }
    }

    pub(super) fn touch(&mut self, moved: &[&scattered::Scattered<slot::Position>]) {
        if self.floor.is_none() {
            return;
        }
        for &vector in moved {
            for &position in vector.keys_slice() {
                self.mark(position);
            }
        }
    }

    pub(super) fn clear_flags(
        flags: &mut index::Vec<slot::Position, bool>,
        slice: &[slot::Position],
    ) {
        for &pos in slice {
            if let Some(flag) = flags.get_mut(pos) {
                *flag = false;
            }
        }
    }

    #[inline]
    pub(super) fn evaluate<const STRICT: bool>(
        &mut self,
        rows: &scoring::Rows<'_>,
        tol: f64,
        excluded: &impl Fn(slot::Position) -> bool,
    ) -> Result<(Option<scoring::Choice>, u64), session::InvariantError> {
        let Some(floor) = self.floor else {
            return Ok((None, 0));
        };
        let mut entries = std::mem::take(&mut self.work_entries);
        entries.clear();
        std::mem::swap(&mut entries, &mut self.entries);
        let mut dirty = std::mem::take(&mut self.work_dirty);
        dirty.clear();
        std::mem::swap(&mut dirty, &mut self.dirty);
        let mut kept = std::mem::take(&mut self.kept);
        kept.clear();
        let mut best: Option<scoring::Choice> = None;
        let mut checked = 0_u64;
        let mut failed = false;
        let mut error = None;

        for (idx, &position) in entries.iter().enumerate() {
            checked = checked.saturating_add(1);
            let (var, infeasibility) = match rows.row_infeasibility_with::<STRICT>(position, tol) {
                Ok(pair) => pair,
                Err(err) => {
                    Shortlist::clear_flags(
                        &mut self.in_entries,
                        entries.get(idx..).unwrap_or_default(),
                    );
                    error = Some(err);
                    failed = true;
                    break;
                }
            };
            if infeasibility.is_nan() {
                Shortlist::clear_flags(
                    &mut self.in_entries,
                    entries.get(idx..).unwrap_or_default(),
                );
                failed = true;
                break;
            }
            if infeasibility == 0.0 {
                Shortlist::clear_flags(&mut self.in_entries, &[position]);
                continue;
            }
            let weight = match rows.weight(position) {
                Ok(w) => w,
                Err(err) => {
                    Shortlist::clear_flags(
                        &mut self.in_entries,
                        entries.get(idx..).unwrap_or_default(),
                    );
                    error = Some(err);
                    failed = true;
                    break;
                }
            };
            let score = scoring::Choice::score(infeasibility, weight);
            if floor.admits(score, var) {
                kept.push(position);
                if !excluded(position) {
                    best = scoring::Choice::better_with_score(
                        best,
                        position,
                        var,
                        infeasibility,
                        score,
                    );
                }
            } else {
                Shortlist::clear_flags(&mut self.in_entries, &[position]);
            }
        }

        if failed {
            Shortlist::clear_flags(&mut self.in_dirty, &dirty);
        } else {
            for (idx, &position) in dirty.iter().enumerate() {
                Shortlist::clear_flags(&mut self.in_dirty, &[position]);
                checked = checked.saturating_add(1);
                let (var, infeasibility) =
                    match rows.row_infeasibility_with::<STRICT>(position, tol) {
                        Ok(pair) => pair,
                        Err(err) => {
                            Shortlist::clear_flags(
                                &mut self.in_dirty,
                                dirty.get(idx.saturating_add(1)..).unwrap_or_default(),
                            );
                            error = Some(err);
                            failed = true;
                            break;
                        }
                    };
                if infeasibility.is_nan() {
                    Shortlist::clear_flags(
                        &mut self.in_dirty,
                        dirty.get(idx.saturating_add(1)..).unwrap_or_default(),
                    );
                    failed = true;
                    break;
                }
                if infeasibility == 0.0 {
                    continue;
                }
                let weight = match rows.weight(position) {
                    Ok(w) => w,
                    Err(err) => {
                        Shortlist::clear_flags(
                            &mut self.in_dirty,
                            dirty.get(idx.saturating_add(1)..).unwrap_or_default(),
                        );
                        error = Some(err);
                        failed = true;
                        break;
                    }
                };
                let score = scoring::Choice::score(infeasibility, weight);
                if floor.admits(score, var) {
                    let mut fresh = true;
                    if let Some(flag) = self.in_entries.get_mut(position) {
                        fresh = !*flag;
                        if fresh {
                            *flag = true;
                            kept.push(position);
                        }
                    }
                    if fresh && !excluded(position) {
                        best = scoring::Choice::better_with_score(
                            best,
                            position,
                            var,
                            infeasibility,
                            score,
                        );
                    }
                }
            }
        }

        entries.clear();
        dirty.clear();
        self.work_entries = entries;
        self.work_dirty = dirty;

        if failed || kept.len() > Shortlist::MAX_ENTRIES {
            Shortlist::clear_flags(&mut self.in_entries, &kept);
            kept.clear();
            self.kept = kept;
            self.floor = None;
            return error.map_or(Ok((None, checked)), Err);
        }

        self.kept = std::mem::replace(&mut self.entries, kept);
        match best {
            Some(top) if floor.admits(top.score, top.leaving.var) => Ok((Some(top), checked)),
            _ => {
                self.clear();
                Ok((None, checked))
            }
        }
    }

    pub(super) fn push_top_k(
        top_k: &mut Vec<(f64, slot::Var, slot::Position)>,
        (score, var, position): (f64, slot::Var, slot::Position),
        kth_floor: &mut (f64, slot::Var),
        skip_bound: &mut f64,
        evict_floor: &mut f64,
        dropped_floor: &mut ShortlistFloor,
    ) {
        if !score.is_finite() {
            *dropped_floor = ShortlistFloor {
                score: f64::INFINITY,
                var: None,
            };
            return;
        }
        let beats = |&(s, v, _): &(f64, slot::Var, slot::Position)| -> bool {
            s > score || (s == score && v < var)
        };
        let update_bounds = |top_k: &[(f64, slot::Var, slot::Position)],
                             kth_floor: &mut (f64, slot::Var),
                             skip_bound: &mut f64,
                             evict_floor: &mut f64| {
            if let Some(&(s, v, _)) = top_k.last() {
                *kth_floor = (s, v);
                if s.is_finite() && s >= Shortlist::SCORE_MIN {
                    *skip_bound = Shortlist::SKIP_FACTOR * s;
                    *evict_floor = Shortlist::EVICT_SAFETY * s;
                } else {
                    *skip_bound = 0.0;
                    *evict_floor = 0.0;
                }
            }
        };
        if top_k.len() < Shortlist::LIMIT {
            let at = top_k.partition_point(beats);
            top_k.insert(at, (score, var, position));
            if top_k.len() == Shortlist::LIMIT {
                update_bounds(top_k, kth_floor, skip_bound, evict_floor);
            }
        } else if score > kth_floor.0 || (score == kth_floor.0 && var < kth_floor.1) {
            if let Some((ev_score, ev_var, _)) = top_k.pop() {
                dropped_floor.raise(ev_score, Some(ev_var));
            }
            let at = top_k.partition_point(beats);
            top_k.insert(at, (score, var, position));
            update_bounds(top_k, kth_floor, skip_bound, evict_floor);
        } else {
            dropped_floor.raise(score, Some(var));
        }
    }
}
