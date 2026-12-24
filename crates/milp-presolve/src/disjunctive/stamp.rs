//! Shared stamp-isolated column bound and row span scratch buffers for branch probing.

use milp_core::domain;

use super::super::{disjunctive_eval, math, working};

/// Compact tentative column bound and openness flags for branch probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TentativeBound {
    pub(crate) lo: i64,
    pub(crate) hi: i64,
    pub(crate) lo_open: bool,
    pub(crate) hi_open: bool,
}

impl TentativeBound {
    pub(crate) const fn as_tuple(self) -> (i64, i64, bool, bool) {
        (self.lo, self.hi, self.lo_open, self.hi_open)
    }
}

/// Flat snapshot of per-column bounds and openness flags.
#[derive(Clone, Debug)]
pub(crate) struct ColBoundSnapshot {
    pub(crate) lo: Vec<i64>,
    pub(crate) hi: Vec<i64>,
    pub(crate) lo_open: Vec<bool>,
    pub(crate) hi_open: Vec<bool>,
}

impl ColBoundSnapshot {
    /// Allocates a zeroed snapshot for `num_cols` columns.
    pub(crate) fn zeros(num_cols: usize) -> Self {
        Self {
            lo: vec![0; num_cols],
            hi: vec![0; num_cols],
            lo_open: vec![false; num_cols],
            hi_open: vec![false; num_cols],
        }
    }

    /// Initializes a snapshot copied from `ws`'s active column boxes and openness flags.
    pub(crate) fn from_working(ws: &working::Working) -> Self {
        Self {
            lo: ws.cols.boxes.iter().map(|b| b.lower()).collect(),
            hi: ws.cols.boxes.iter().map(|b| b.upper()).collect(),
            lo_open: ws.cols.opens.iter().map(|o| o.lower_open).collect(),
            hi_open: ws.cols.opens.iter().map(|o| o.upper_open).collect(),
        }
    }

    /// Appends newly created columns from `ws` starting at `from_idx`.
    pub(crate) fn extend_from_working(&mut self, ws: &working::Working, from_idx: usize) {
        let new_cols = ws.cols.boxes.len();
        for (b, o) in ws
            .cols
            .boxes
            .get(from_idx..new_cols)
            .unwrap_or(&[])
            .iter()
            .zip(ws.cols.opens.get(from_idx..new_cols).unwrap_or(&[]).iter())
        {
            self.lo.push(b.lower());
            self.hi.push(b.upper());
            self.lo_open.push(o.lower_open);
            self.hi_open.push(o.upper_open);
        }
    }

    /// Overwrites every column entry from `ws`'s active boxes and openness flags.
    pub(crate) fn sync_from_working(&mut self, ws: &working::Working) {
        for (c_idx, (b, o)) in ws.cols.boxes.iter().zip(ws.cols.opens.iter()).enumerate() {
            self.set(
                c_idx,
                TentativeBound {
                    lo: b.lower(),
                    hi: b.upper(),
                    lo_open: o.lower_open,
                    hi_open: o.upper_open,
                },
            );
        }
    }

    /// Reads the tentative bound for column `idx` if in range.
    pub(crate) fn get(&self, idx: usize) -> Option<TentativeBound> {
        Some(TentativeBound {
            lo: *self.lo.get(idx)?,
            hi: *self.hi.get(idx)?,
            lo_open: *self.lo_open.get(idx)?,
            hi_open: *self.hi_open.get(idx)?,
        })
    }

    /// Stores `bounds` for column `idx` if in range.
    pub(crate) fn set(&mut self, idx: usize, bounds: TentativeBound) {
        if let Some(v) = self.lo.get_mut(idx) {
            *v = bounds.lo;
        }
        if let Some(v) = self.hi.get_mut(idx) {
            *v = bounds.hi;
        }
        if let Some(v) = self.lo_open.get_mut(idx) {
            *v = bounds.lo_open;
        }
        if let Some(v) = self.hi_open.get_mut(idx) {
            *v = bounds.hi_open;
        }
    }
}

/// Stamp-isolated tentative column bound overrides with `O(touched)` branch reset.
pub(crate) struct StampedColBounds {
    pub(crate) col_stamp: Vec<u32>,
    pub(crate) cur_col_stamp: u32,
    pub(crate) lo_override: Vec<i64>,
    pub(crate) hi_override: Vec<i64>,
    pub(crate) lo_open_override: Vec<bool>,
    pub(crate) hi_open_override: Vec<bool>,
    pub(crate) touched_cols: Vec<u32>,
    pub(crate) queued: Vec<u32>,
    pub(crate) queue: Vec<u32>,
    pub(crate) flushed: ColBoundSnapshot,
}

impl StampedColBounds {
    /// Allocates stamped override buffers for `num_cols` using `flushed` as initial snapshot.
    pub(crate) fn new(num_cols: usize, flushed: ColBoundSnapshot) -> Self {
        Self {
            col_stamp: vec![0; num_cols],
            cur_col_stamp: 0,
            lo_override: vec![0; num_cols],
            hi_override: vec![0; num_cols],
            lo_open_override: vec![false; num_cols],
            hi_open_override: vec![false; num_cols],
            touched_cols: Vec::new(),
            queued: vec![0; num_cols],
            queue: Vec::new(),
            flushed,
        }
    }

    /// Grows per-column arrays when `ws` gains columns past `prev_cols`.
    pub(crate) fn extend_from_working(&mut self, ws: &working::Working, prev_cols: usize) {
        let new_cols = ws.cols.boxes.len();
        if new_cols <= prev_cols {
            return;
        }
        self.col_stamp.resize(new_cols, 0);
        self.lo_override.resize(new_cols, 0);
        self.hi_override.resize(new_cols, 0);
        self.lo_open_override.resize(new_cols, false);
        self.hi_open_override.resize(new_cols, false);
        self.queued.resize(new_cols, 0);
        self.flushed.extend_from_working(ws, prev_cols);
    }

    /// Advances the column stamp and clears touched/queued lists in `O(1)`.
    pub(crate) fn begin_branch(&mut self) {
        if self.cur_col_stamp >= u32::MAX - 2 {
            self.col_stamp.fill(0);
            self.queued.fill(0);
            self.cur_col_stamp = 0;
        }
        self.cur_col_stamp = self.cur_col_stamp.saturating_add(1);
        self.touched_cols.clear();
        self.queue.clear();
    }

    /// Borrows a read-only overlay view over `ws`.
    pub(crate) fn boxes_view<'a>(
        &'a self,
        ws: &'a working::Working,
    ) -> disjunctive_eval::BranchBoxes<'a> {
        disjunctive_eval::BranchBoxes {
            ws,
            col_stamp: &self.col_stamp,
            cur_col_stamp: self.cur_col_stamp,
            lo_override: &self.lo_override,
            hi_override: &self.hi_override,
            lo_open_override: &self.lo_open_override,
            hi_open_override: &self.hi_open_override,
        }
    }

    /// Returns the active `(lo, hi, lo_open, hi_open)` box for `slot`.
    pub(crate) fn cur_box(
        &self,
        ws: &working::Working,
        slot: u32,
    ) -> Option<(i64, i64, bool, bool)> {
        self.boxes_view(ws).cur_box(slot)
    }

    /// Tightens one side of `slot` in the active branch, returning `None` on domain conflict.
    pub(crate) fn tighten_branch_col(
        &mut self,
        ws: &working::Working,
        slot: u32,
        side: domain::Side,
        val: i64,
    ) -> Option<bool> {
        let idx = slot as usize;
        let (cur_lo, cur_hi, cur_lo_open, cur_hi_open) = self.cur_box(ws, slot)?;
        let (new_lo, new_lo_open) = match side {
            domain::Side::Lower => {
                if !cur_lo_open && val <= cur_lo {
                    (cur_lo, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Upper => (cur_lo, cur_lo_open),
        };
        let (new_hi, new_hi_open) = match side {
            domain::Side::Upper => {
                if !cur_hi_open && val >= cur_hi {
                    (cur_hi, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Lower => (cur_hi, cur_hi_open),
        };

        if !new_lo_open && !new_hi_open && new_lo > new_hi {
            return None;
        }

        let changed = (new_lo_open != cur_lo_open)
            || (new_hi_open != cur_hi_open)
            || (!new_lo_open && new_lo != cur_lo)
            || (!new_hi_open && new_hi != cur_hi);
        if !changed {
            return Some(false);
        }

        if self.col_stamp.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(st) = self.col_stamp.get_mut(idx) {
                *st = self.cur_col_stamp;
            }
            self.flushed.set(
                idx,
                TentativeBound {
                    lo: cur_lo,
                    hi: cur_hi,
                    lo_open: cur_lo_open,
                    hi_open: cur_hi_open,
                },
            );
            self.touched_cols.push(slot);
        }

        if let Some(slot_lo) = self.lo_override.get_mut(idx) {
            *slot_lo = new_lo;
        }
        if let Some(slot_hi) = self.hi_override.get_mut(idx) {
            *slot_hi = new_hi;
        }
        if let Some(slot_lo_o) = self.lo_open_override.get_mut(idx) {
            *slot_lo_o = new_lo_open;
        }
        if let Some(slot_hi_o) = self.hi_open_override.get_mut(idx) {
            *slot_hi_o = new_hi_open;
        }

        if self.queued.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(q) = self.queued.get_mut(idx) {
                *q = self.cur_col_stamp;
            }
            self.queue.push(slot);
        }

        Some(true)
    }

    /// Pops `c_slot`'s queued flag and swaps its flushed snapshot to current bounds.
    /// Returns `(old_box, new_box)`.
    pub(crate) fn flush_col(
        &mut self,
        ws: &working::Working,
        c_slot: u32,
    ) -> Option<(TentativeBound, TentativeBound)> {
        let c_idx = c_slot as usize;
        if let Some(q) = self.queued.get_mut(c_idx) {
            *q = 0;
        }
        let (lo, hi, lo_open, hi_open) = self.cur_box(ws, c_slot)?;
        let new_box = TentativeBound {
            lo,
            hi,
            lo_open,
            hi_open,
        };
        let old_box = self.flushed.get(c_idx)?;
        self.flushed.set(c_idx, new_box);
        Some((old_box, new_box))
    }
}

/// Stamp-isolated incremental residual row spans for branch probing.
pub(crate) struct StampedRowSpans {
    pub(crate) row_stamp: Vec<u32>,
    pub(crate) overflow_stamp: Vec<u32>,
    pub(crate) cur_row_stamp: u32,
    pub(crate) row_least: Vec<i128>,
    pub(crate) row_most: Vec<i128>,
    pub(crate) row_open_lo: Vec<usize>,
    pub(crate) row_open_hi: Vec<usize>,
    /// Upper bound on any term's activity change, valid for the stamped branch.
    pub(crate) row_max_step: Vec<i128>,
}

impl StampedRowSpans {
    /// Allocates zeroed row-span buffers for `num_rows`.
    pub(crate) fn new(num_rows: usize) -> Self {
        Self {
            row_stamp: vec![0; num_rows],
            overflow_stamp: vec![0; num_rows],
            cur_row_stamp: 0,
            row_least: vec![0; num_rows],
            row_most: vec![0; num_rows],
            row_open_lo: vec![0; num_rows],
            row_open_hi: vec![0; num_rows],
            row_max_step: vec![i128::MAX; num_rows],
        }
    }

    /// Grows per-row arrays to hold at least `num_rows` entries.
    pub(crate) fn ensure_capacity(&mut self, num_rows: usize) {
        if self.row_stamp.len() < num_rows {
            self.row_stamp.resize(num_rows, 0);
            self.overflow_stamp.resize(num_rows, 0);
            self.row_least.resize(num_rows, 0);
            self.row_most.resize(num_rows, 0);
            self.row_open_lo.resize(num_rows, 0);
            self.row_open_hi.resize(num_rows, 0);
            self.row_max_step.resize(num_rows, i128::MAX);
        }
    }

    /// Advances the row stamp in `O(1)`.
    pub(crate) fn begin_branch(&mut self) {
        if self.cur_row_stamp >= u32::MAX - 2 {
            self.row_stamp.fill(0);
            self.overflow_stamp.fill(0);
            self.cur_row_stamp = 0;
        }
        self.cur_row_stamp = self.cur_row_stamp.saturating_add(1);
    }

    /// Returns `true` if `r_idx` overflowed and was disabled for the current branch.
    pub(crate) fn is_overflowed(&self, r_idx: usize) -> bool {
        self.overflow_stamp.get(r_idx).copied() == Some(self.cur_row_stamp)
    }

    /// Disables `r_idx` for the remainder of the current branch after a span overflow.
    pub(crate) fn mark_overflowed(&mut self, r_idx: usize) {
        if let Some(st) = self.overflow_stamp.get_mut(r_idx) {
            *st = self.cur_row_stamp;
        }
    }

    /// Returns the stamped span for `r_idx` if initialized and not disabled in the current branch.
    pub(crate) fn get_stamped(&self, r_idx: usize) -> Option<math::Span> {
        if self.is_overflowed(r_idx)
            || self.row_stamp.get(r_idx).copied() != Some(self.cur_row_stamp)
        {
            return None;
        }
        Some(math::Span {
            least: *self.row_least.get(r_idx)?,
            most: *self.row_most.get(r_idx)?,
            open_least: *self.row_open_lo.get(r_idx)?,
            open_most: *self.row_open_hi.get(r_idx)?,
        })
    }

    /// Stamps and stores `span` and its term-step bound for `r_idx` in the current branch.
    pub(crate) fn store(&mut self, r_idx: usize, span: math::Span, max_step: i128) {
        if let Some(st) = self.row_stamp.get_mut(r_idx) {
            *st = self.cur_row_stamp;
        }
        self.set_max_step(r_idx, max_step);
        self.update(r_idx, span);
    }

    /// Returns the term-step bound of an already-stamped row, or `i128::MAX` if unknown.
    pub(crate) fn max_step(&self, r_idx: usize) -> i128 {
        self.row_max_step.get(r_idx).copied().unwrap_or(i128::MAX)
    }

    /// Replaces the term-step bound of an already-stamped row after a rescan.
    pub(crate) fn set_max_step(&mut self, r_idx: usize, max_step: i128) {
        if let Some(step) = self.row_max_step.get_mut(r_idx) {
            *step = max_step;
        }
    }

    /// Updates an already-stamped span for `r_idx`.
    pub(crate) fn update(&mut self, r_idx: usize, span: math::Span) {
        if let Some(rl) = self.row_least.get_mut(r_idx) {
            *rl = span.least;
        }
        if let Some(rm) = self.row_most.get_mut(r_idx) {
            *rm = span.most;
        }
        if let Some(ol) = self.row_open_lo.get_mut(r_idx) {
            *ol = span.open_least;
        }
        if let Some(oh) = self.row_open_hi.get_mut(r_idx) {
            *oh = span.open_most;
        }
    }
}
