//! Shortlist buffer and admission floor for linear-scan dual CHUZR.

use milp_core::index;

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
}
