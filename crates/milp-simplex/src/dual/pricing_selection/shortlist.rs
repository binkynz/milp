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

// Why a sweep of the listed rows gave up.
enum Halt {
    Fault(session::InvariantError),
    NotANumber,
}

// The rows a sweep keeps, the best of them open to selection, and how many it looked at.
struct Sweep {
    kept: Vec<slot::Position>,
    best: Option<scoring::Choice>,
    checked: u64,
}

impl Sweep {
    #[inline]
    fn offer(
        &mut self,
        position: slot::Position,
        scored: Scored,
        excluded: &impl Fn(slot::Position) -> bool,
    ) {
        if !excluded(position) {
            self.best = scoring::Choice::better_with_score(
                self.best.take(),
                position,
                scored.var,
                scored.infeasibility,
                scored.score,
            );
        }
    }
}

// An infeasible row's basic variable, violation and score.
#[derive(Clone, Copy)]
struct Scored {
    var: slot::Var,
    infeasibility: f64,
    score: f64,
}

impl Scored {
    // `None` for a feasible row.
    #[inline]
    fn of<const STRICT: bool>(
        rows: &scoring::Rows<'_>,
        position: slot::Position,
        tol: f64,
    ) -> Result<Option<Scored>, Halt> {
        let (var, infeasibility) = rows
            .row_infeasibility_with::<STRICT>(position, tol)
            .map_err(Halt::Fault)?;
        if infeasibility.is_nan() {
            return Err(Halt::NotANumber);
        }
        if infeasibility == 0.0 {
            return Ok(None);
        }
        let weight = rows.weight(position).map_err(Halt::Fault)?;
        Ok(Some(Scored {
            var,
            infeasibility,
            score: scoring::Choice::score(infeasibility, weight),
        }))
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
    /// Weakest-first min-heap while populated by [`Shortlist::push_top_k`], until sorted
    /// descending by `Selection::listed`.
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
        let mut sweep = Sweep {
            kept,
            best: None,
            checked: 0,
        };

        let mut swept =
            self.sweep_entries::<STRICT>(&entries, (rows, tol, floor), excluded, &mut sweep);
        if swept.is_ok() {
            swept = self.sweep_dirty::<STRICT>(&dirty, (rows, tol, floor), excluded, &mut sweep);
        } else {
            Shortlist::clear_flags(&mut self.in_dirty, &dirty);
        }

        entries.clear();
        dirty.clear();
        self.work_entries = entries;
        self.work_dirty = dirty;

        let Sweep {
            mut kept,
            best,
            checked,
        } = sweep;
        if swept.is_err() || kept.len() > Shortlist::MAX_ENTRIES {
            Shortlist::clear_flags(&mut self.in_entries, &kept);
            kept.clear();
            self.kept = kept;
            self.floor = None;
            return match swept {
                Err(Halt::Fault(error)) => Err(error),
                Err(Halt::NotANumber) | Ok(()) => Ok((None, checked)),
            };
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

    // Keeps the listed rows still above the floor, unlisting the others and, on a halt, the rest.
    #[inline]
    fn sweep_entries<const STRICT: bool>(
        &mut self,
        entries: &[slot::Position],
        (rows, tol, floor): (&scoring::Rows<'_>, f64, ShortlistFloor),
        excluded: &impl Fn(slot::Position) -> bool,
        sweep: &mut Sweep,
    ) -> Result<(), Halt> {
        for (idx, &position) in entries.iter().enumerate() {
            sweep.checked = sweep.checked.saturating_add(1);
            let scored = match Scored::of::<STRICT>(rows, position, tol) {
                Ok(scored) => scored,
                Err(halt) => {
                    let rest = entries.get(idx..).unwrap_or_default();
                    Shortlist::clear_flags(&mut self.in_entries, rest);
                    return Err(halt);
                }
            };
            match scored {
                Some(scored) if floor.admits(scored.score, scored.var) => {
                    sweep.kept.push(position);
                    sweep.offer(position, scored, excluded);
                }
                _ => Shortlist::clear_flags(&mut self.in_entries, &[position]),
            }
        }
        Ok(())
    }

    // Lists the touched rows now above the floor, unmarking all of them.
    #[inline]
    fn sweep_dirty<const STRICT: bool>(
        &mut self,
        dirty: &[slot::Position],
        (rows, tol, floor): (&scoring::Rows<'_>, f64, ShortlistFloor),
        excluded: &impl Fn(slot::Position) -> bool,
        sweep: &mut Sweep,
    ) -> Result<(), Halt> {
        for (idx, &position) in dirty.iter().enumerate() {
            Shortlist::clear_flags(&mut self.in_dirty, &[position]);
            sweep.checked = sweep.checked.saturating_add(1);
            let scored = match Scored::of::<STRICT>(rows, position, tol) {
                Ok(scored) => scored,
                Err(halt) => {
                    let rest = dirty.get(idx.saturating_add(1)..).unwrap_or_default();
                    Shortlist::clear_flags(&mut self.in_dirty, rest);
                    return Err(halt);
                }
            };
            let Some(scored) = scored.filter(|row| floor.admits(row.score, row.var)) else {
                continue;
            };
            if let Some(flag) = self.in_entries.get_mut(position) {
                if *flag {
                    continue;
                }
                *flag = true;
                sweep.kept.push(position);
            }
            sweep.offer(position, scored, excluded);
        }
        Ok(())
    }

    #[inline]
    fn weaker(a: (f64, slot::Var, slot::Position), b: (f64, slot::Var, slot::Position)) -> bool {
        a.0 < b.0 || (a.0 == b.0 && a.1 > b.1)
    }

    #[inline]
    fn sift_up(
        top_k: &mut [(f64, slot::Var, slot::Position)],
        mut idx: usize,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"shortlist::sift_up",
        };
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let child_val = *top_k.get(idx).ok_or(missing)?;
            let parent_val = *top_k.get(parent).ok_or(missing)?;
            if !Shortlist::weaker(child_val, parent_val) {
                break;
            }
            top_k.swap(idx, parent);
            idx = parent;
        }
        Ok(())
    }

    #[inline]
    fn sift_down(
        top_k: &mut [(f64, slot::Var, slot::Position)],
        mut idx: usize,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"shortlist::sift_down",
        };
        let len = top_k.len();
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let lval = *top_k.get(left).ok_or(missing)?;
            let smallest =
                if right < len && Shortlist::weaker(*top_k.get(right).ok_or(missing)?, lval) {
                    right
                } else {
                    left
                };
            let cur_val = *top_k.get(idx).ok_or(missing)?;
            let small_val = *top_k.get(smallest).ok_or(missing)?;
            if !Shortlist::weaker(small_val, cur_val) {
                break;
            }
            top_k.swap(idx, smallest);
            idx = smallest;
        }
        Ok(())
    }

    // Maintains `top_k` as a weakest-first min-heap of at most `Shortlist::LIMIT` entries until
    // sorted descending in `Selection::listed`.
    pub(super) fn push_top_k(
        top_k: &mut Vec<(f64, slot::Var, slot::Position)>,
        (score, var, position): (f64, slot::Var, slot::Position),
        kth_floor: &mut (f64, slot::Var),
        skip_bound: &mut f64,
        evict_floor: &mut f64,
        dropped_floor: &mut ShortlistFloor,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"shortlist::push_top_k",
        };
        if !score.is_finite() {
            *dropped_floor = ShortlistFloor {
                score: f64::INFINITY,
                var: None,
            };
            return Ok(());
        }
        let update_bounds = |top_k: &[(f64, slot::Var, slot::Position)],
                             kth_floor: &mut (f64, slot::Var),
                             skip_bound: &mut f64,
                             evict_floor: &mut f64|
         -> Result<(), session::InvariantError> {
            let &(s, v, _) = top_k.first().ok_or(missing)?;
            *kth_floor = (s, v);
            if s.is_finite() && s >= Shortlist::SCORE_MIN {
                *skip_bound = Shortlist::SKIP_FACTOR * s;
                *evict_floor = Shortlist::EVICT_SAFETY * s;
            } else {
                *skip_bound = 0.0;
                *evict_floor = 0.0;
            }
            Ok(())
        };
        if top_k.len() < Shortlist::LIMIT {
            let idx = top_k.len();
            top_k.push((score, var, position));
            Shortlist::sift_up(top_k, idx)?;
            if top_k.len() == Shortlist::LIMIT {
                update_bounds(top_k, kth_floor, skip_bound, evict_floor)?;
            }
        } else if score > kth_floor.0 || (score == kth_floor.0 && var < kth_floor.1) {
            let root = top_k.first_mut().ok_or(missing)?;
            dropped_floor.raise(root.0, Some(root.1));
            *root = (score, var, position);
            Shortlist::sift_down(top_k, 0)?;
            update_bounds(top_k, kth_floor, skip_bound, evict_floor)?;
        } else {
            dropped_floor.raise(score, Some(var));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::slot;

    fn push_sorted_reference(
        top_k: &mut Vec<(f64, slot::Var, slot::Position)>,
        entry: (f64, slot::Var, slot::Position),
        kth_floor: &mut (f64, slot::Var),
        skip_bound: &mut f64,
        evict_floor: &mut f64,
        dropped_floor: &mut super::ShortlistFloor,
    ) {
        let (score, var, _) = entry;
        if !score.is_finite() {
            *dropped_floor = super::ShortlistFloor {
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
                if s.is_finite() && s >= super::Shortlist::SCORE_MIN {
                    *skip_bound = super::Shortlist::SKIP_FACTOR * s;
                    *evict_floor = super::Shortlist::EVICT_SAFETY * s;
                } else {
                    *skip_bound = 0.0;
                    *evict_floor = 0.0;
                }
            }
        };
        if top_k.len() < super::Shortlist::LIMIT {
            let at = top_k.partition_point(beats);
            top_k.insert(at, entry);
            if top_k.len() == super::Shortlist::LIMIT {
                update_bounds(top_k, kth_floor, skip_bound, evict_floor);
            }
        } else if score > kth_floor.0 || (score == kth_floor.0 && var < kth_floor.1) {
            if let Some((ev_score, ev_var, _)) = top_k.pop() {
                dropped_floor.raise(ev_score, Some(ev_var));
            }
            let at = top_k.partition_point(beats);
            top_k.insert(at, entry);
            update_bounds(top_k, kth_floor, skip_bound, evict_floor);
        } else {
            dropped_floor.raise(score, Some(var));
        }
    }

    fn assert_matches_reference(stream: &[(f64, u32, u32)]) {
        let mut heap = Vec::new();
        let mut h_kth = (0.0_f64, slot::Var::from_slot(u32::MAX));
        let mut h_skip = 0.0_f64;
        let mut h_evict = 0.0_f64;
        let mut h_dropped = super::ShortlistFloor::zero();

        let mut sorted = Vec::new();
        let mut s_kth = (0.0_f64, slot::Var::from_slot(u32::MAX));
        let mut s_skip = 0.0_f64;
        let mut s_evict = 0.0_f64;
        let mut s_dropped = super::ShortlistFloor::zero();

        for &(score, var_id, pos_id) in stream {
            let entry = (
                score,
                slot::Var::from_slot(var_id),
                slot::Position::from_slot(pos_id),
            );
            super::Shortlist::push_top_k(
                &mut heap,
                entry,
                &mut h_kth,
                &mut h_skip,
                &mut h_evict,
                &mut h_dropped,
            )
            .unwrap();
            push_sorted_reference(
                &mut sorted,
                entry,
                &mut s_kth,
                &mut s_skip,
                &mut s_evict,
                &mut s_dropped,
            );
            assert_eq!(h_kth, s_kth);
            assert_eq!(h_skip.to_bits(), s_skip.to_bits());
            assert_eq!(h_evict.to_bits(), s_evict.to_bits());
            assert_eq!(h_dropped, s_dropped);
            assert_eq!(heap.len(), sorted.len());
            if let (Some(&root), Some(&last)) = (heap.first(), sorted.last()) {
                let mut check = heap.clone();
                check.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                assert_eq!(check, sorted);
                assert_eq!(root, last);
            }
        }
    }

    #[test]
    fn heap_push_top_k_matches_sorted_reference() {
        for len in [63_u32, 64, 65, 200] {
            let ascending: Vec<(f64, u32, u32)> =
                (0..len).map(|i| (f64::from(i) + 1.0, i, i)).collect();
            assert_matches_reference(&ascending);

            let tied_desc_var: Vec<(f64, u32, u32)> =
                (0..len).map(|i| (7.5, len.saturating_sub(i), i)).collect();
            assert_matches_reference(&tied_desc_var);

            let mut vars: Vec<u32> = (0..len).collect();
            let mut mixed = Vec::with_capacity(len as usize);
            let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
            for i in (1..vars.len()).rev() {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let j =
                    usize::try_from((rng >> 32) % u64::try_from(i + 1).unwrap_or(1)).unwrap_or(0);
                vars.swap(i, j);
            }
            for (i, var) in vars.into_iter().enumerate() {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bucket = u32::try_from((rng >> 56) % 12).unwrap_or(0);
                mixed.push((
                    f64::from(bucket + 1) * 0.25,
                    var,
                    u32::try_from(i).unwrap_or(0),
                ));
            }
            assert_matches_reference(&mixed);
        }

        let mut with_inf: Vec<(f64, u32, u32)> =
            (0..70_u32).map(|i| (f64::from(i) + 1.0, i, i)).collect();
        with_inf.push((f64::INFINITY, 1, 70));
        assert_matches_reference(&with_inf);
    }
}
