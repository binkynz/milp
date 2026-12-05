//! LU pipeline with singleton passes and Markowitz pivot search.
//!
//! Parking of lines with no acceptable entry until a change can make one acceptable.
//!
//! # References
//!
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its application to linear programming. Management Science 3(3):255-269.
//! - William Orchard-Hays (1968). Advanced Linear-Programming Computing Techniques. McGraw-Hill, New York.
//! - Zahari Zlatev (1980). On some pivotal strategies in Gaussian elimination by sparse technique. SIAM Journal on Numerical Analysis 17(1):18-30.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::factor::{active, eta, submatrix, upper};
use crate::index::Key as _;
use crate::{index, invariant, sparse, tolerance};

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

struct Cancel<'a> {
    flag: Option<&'a AtomicBool>,
    #[cfg(test)]
    trip: &'a mut CancelTrip,
}

impl Cancel<'_> {
    #[inline]
    fn poll(&mut self) -> bool {
        #[cfg(test)]
        {
            self.trip.poll(self.flag)
        }
        #[cfg(not(test))]
        {
            cancelled(self.flag)
        }
    }
}

#[cfg(test)]
#[derive(Clone, Debug, Default)]
struct CancelTrip(Option<u32>);

#[cfg(test)]
impl PartialEq for CancelTrip {
    fn eq(&self, _: &CancelTrip) -> bool {
        true
    }
}

#[cfg(test)]
impl CancelTrip {
    fn poll(&mut self, cancel: Option<&AtomicBool>) -> bool {
        if let Some(ref mut remaining) = self.0 {
            if *remaining == 0 {
                if let Some(flag) = cancel {
                    flag.store(true, Ordering::Relaxed);
                }
                self.0 = None;
            } else {
                *remaining -= 1;
            }
        }
        cancelled(cancel)
    }
}

// The machinery that turns a basic list into L and U: the shape it factorises, the active
// submatrix, the singleton passes, the Markowitz kernel and their shared marks.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Elimination {
    rows: u32,
    structurals: u32,
    active: active::Active,
    prepass: Prepass,
    kernel: Kernel,
    workspace: submatrix::Workspace,
    placement: index::Vec<index::Row, Placement>,
    #[cfg(test)]
    trip: CancelTrip,
}

// How a factorisation attempt ended: every row pivoted, the kernel ran out of acceptable pivots
// and the rows left need repair, or cooperative cancellation triggered mid-elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Completion {
    Complete,
    Stuck,
    Cancelled,
}

// Whether elimination is currently running on the sparse submatrix or a dense trailing block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EliminationStage {
    #[default]
    Sparse,
    Dense,
}

impl Elimination {
    pub(crate) fn new(rows: u32, structurals: u32) -> Elimination {
        let mut workspace = submatrix::Workspace::new();
        workspace.reset(rows);

        Elimination {
            rows,
            structurals,
            active: active::Active::new(),
            prepass: Prepass::new(),
            kernel: Kernel::default(),
            workspace,
            placement: index::Vec::new(),
            #[cfg(test)]
            trip: CancelTrip::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn trip_cancel_after(&mut self, polls: u32) {
        self.trip = CancelTrip(Some(polls));
    }

    pub(crate) fn rows(&self) -> u32 {
        self.rows
    }

    pub(crate) fn structurals(&self) -> u32 {
        self.structurals
    }

    // Lines and entries the pivot searches read since the last call.
    pub(crate) fn take_scanned(&mut self) -> u64 {
        self.kernel
            .take_scanned()
            .saturating_add(self.active.take_read())
    }

    // Entries the elimination steps read or wrote since the last call, which steer nothing.
    pub(crate) fn take_eliminated(&mut self) -> u64 {
        self.active.take_eliminated()
    }

    pub(crate) fn fits(
        &self,
        basic: &index::Vec<index::Position, index::Var>,
        matrix: &sparse::Lines<index::Row, f64>,
    ) -> bool {
        basic.count() == self.rows && matrix.count() == self.structurals
    }

    // Logicals pivot on their own row first; the structurals go to the singleton passes and then
    // the kernel.
    pub(crate) fn run(
        &mut self,
        basic: &index::Vec<index::Position, index::Var>,
        matrix: &sparse::Lines<index::Row, f64>,
        threshold: f64,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        cancel: Option<&AtomicBool>,
    ) -> Result<Completion, invariant::Error> {
        #[cfg(test)]
        if self.trip.poll(cancel) {
            return Ok(Completion::Cancelled);
        }
        #[cfg(not(test))]
        if cancelled(cancel) {
            return Ok(Completion::Cancelled);
        }
        let missing = invariant::Error {
            at: "elimination::run",
        };

        upper.reset(self.rows);
        self.active.reset(self.rows);

        self.placement.fill(self.rows, Placement::Active);
        for (position, &var) in basic.iter() {
            if let Some(row) = self.logical(var) {
                let placed = self.placement.get_mut(row).ok_or(missing)?;
                if *placed == Placement::Logical {
                    return Err(invariant::Error {
                        at: "elimination::run duplicate logical",
                    });
                }
                *placed = Placement::Logical;
                upper.pivot(row, position, -1.0)?;
            }
        }

        let mut unpivoted = self
            .placement
            .iter()
            .filter(|&(_, &placed)| placed == Placement::Active);
        for (position, &var) in basic.iter() {
            if self.logical(var).is_some() {
                continue;
            }

            let column = u32::try_from(var.slot()).map_err(|_| missing)?;
            for (row, value) in matrix.line(column).ok_or(missing)? {
                if value == 0.0 {
                    continue;
                }
                match self.placement.get(row).ok_or(missing)? {
                    Placement::Logical => upper.push(row, position, value)?,
                    Placement::Active => self.active.insert(row, position, value)?,
                }
            }

            let (row, _) = unpivoted.next().ok_or(missing)?;
            self.active.activate(row, position)?;
        }
        self.active.sort()?;

        let mut cancel = Cancel {
            flag: cancel,
            #[cfg(test)]
            trip: &mut self.trip,
        };
        if self.prepass.run(
            basic,
            threshold,
            &mut self.active,
            (upper, lower),
            &mut self.workspace,
            &mut cancel,
        )? == Completion::Cancelled
        {
            return Ok(Completion::Cancelled);
        }
        self.kernel.run(
            threshold,
            &mut self.active,
            (upper, lower),
            &mut self.workspace,
            &mut cancel,
        )
    }

    // Each row left unpivoted takes the place of a remaining position with its own logical.
    pub(crate) fn repair(
        &self,
        basic: &mut index::Vec<index::Position, index::Var>,
        replacements: &mut Vec<(index::Position, index::Var)>,
    ) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "elimination::repair",
        };

        for (row, position) in self.active.live_rows().zip(self.active.live_columns()) {
            let logical = u32::try_from(row.slot())
                .ok()
                .and_then(|row| row.checked_add(self.structurals))
                .ok_or(missing)?;
            let slot = basic.get_mut(position).ok_or(missing)?;

            replacements.push((position, *slot));
            *slot = index::Var::from_slot(logical);
        }
        Ok(())
    }

    fn logical(&self, var: index::Var) -> Option<index::Row> {
        let slot = u32::try_from(var.slot()).ok()?;

        slot.checked_sub(self.structurals)
            .filter(|&row| row < self.rows)
            .map(index::Row::from_slot)
    }
}

// Where a row's entries go while factorising: into U behind its own logical's pivot, or into
// the active submatrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Logical,
    Active,
}

// Row and column singleton passes before the Markowitz kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Prepass {
    columns: Vec<(index::Var, index::Position)>,
    rows: Vec<index::Row>,
}

impl Prepass {
    fn new() -> Prepass {
        Prepass {
            columns: Vec::new(),
            rows: Vec::new(),
        }
    }

    fn run(
        &mut self,
        basic: &index::Vec<index::Position, index::Var>,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, invariant::Error> {
        if self.column_singletons(basic, active, (upper, lower), workspace, cancel)?
            == Completion::Cancelled
        {
            return Ok(Completion::Cancelled);
        }
        self.row_singletons(threshold, active, (upper, lower), workspace, cancel)
    }

    fn column_singletons(
        &mut self,
        basic: &index::Vec<index::Position, index::Var>,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, invariant::Error> {
        let missing = invariant::Error {
            at: "prepass::column_singletons",
        };

        self.columns.clear();
        for position in active.live_columns() {
            if active.column_length(position) == Some(1) {
                self.columns
                    .push((*basic.get(position).ok_or(missing)?, position));
            }
        }
        self.columns.sort_unstable();

        let mut head = 0;
        let mut steps = 0_u32;
        while let Some(&(_, position)) = self.columns.get(head) {
            head += 1;
            if (steps & 63) == 0 && cancel.poll() {
                return Ok(Completion::Cancelled);
            }
            steps = steps.wrapping_add(1);

            let Some(&[(row, _)]) = active.column(position) else {
                continue;
            };
            if !active.column_live(position)
                || active
                    .value(row, position)
                    .is_none_or(|value| value.abs() < tolerance::LU_PIVOT_ABSOLUTE)
            {
                continue;
            }

            active.eliminate(row, position, upper, lower, workspace)?;
            for &column in active.touched_columns() {
                if active.column_live(column) && active.column_length(column) == Some(1) {
                    self.columns
                        .push((*basic.get(column).ok_or(missing)?, column));
                }
            }
        }
        Ok(Completion::Complete)
    }

    fn row_singletons(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, invariant::Error> {
        self.rows.clear();
        self.rows.extend(
            active
                .live_rows()
                .filter(|&row| active.row_length(row) == Some(1)),
        );

        let mut head = 0;
        let mut steps = 0_u32;
        while let Some(&row) = self.rows.get(head) {
            head += 1;
            if (steps & 63) == 0 && cancel.poll() {
                return Ok(Completion::Cancelled);
            }
            steps = steps.wrapping_add(1);

            let Some(&[(position, value, _)]) = active.row(row) else {
                continue;
            };
            if !active.row_live(row)
                || !active::Active::acceptable(value, active.maximum(position)?, threshold)
            {
                continue;
            }

            active.eliminate(row, position, upper, lower, workspace)?;
            for &below in active.touched_rows() {
                if active.row_live(below) && active.row_length(below) == Some(1) {
                    self.rows.push(below);
                }
            }
        }
        Ok(Completion::Complete)
    }
}

// Markowitz on the bump, switching to contiguous dense Gaussian elimination once the remaining
// trailing block reaches the density gate.
#[derive(Clone, Debug, Default, PartialEq)]
struct Kernel {
    searched: u32,
    scanned: u64,
    dense: DenseBump,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    cost: u64,
    position: index::Position,
    row: index::Row,
}

// Whether the Markowitz search has seen enough candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Search {
    Continue,
    Stop,
}

impl Kernel {
    // Lines and entries the searches have looked at since the last call.
    fn take_scanned(&mut self) -> u64 {
        std::mem::take(&mut self.scanned)
    }

    fn stage(threshold: f64, active: &active::Active) -> EliminationStage {
        if threshold > 0.25 {
            return EliminationStage::Sparse;
        }
        let rem = u64::from(active.remaining());
        if rem < u64::from(tolerance::DENSE_BUMP_TILE_CAP)
            || rem > u64::from(tolerance::DENSE_BUMP_MAX_ROWS)
        {
            return EliminationStage::Sparse;
        }
        let nnz = active.nonzeros();
        let rem_sq = rem.saturating_mul(rem);
        if nnz.saturating_mul(4) >= rem_sq.saturating_mul(3) {
            EliminationStage::Dense
        } else {
            EliminationStage::Sparse
        }
    }

    fn run(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, invariant::Error> {
        let mut steps = 0_u32;
        while active.remaining() > 0 {
            if (steps & 63) == 0 && cancel.poll() {
                return Ok(Completion::Cancelled);
            }
            steps = steps.wrapping_add(1);

            if Kernel::stage(threshold, active) == EliminationStage::Dense {
                let (completion, scanned) =
                    self.dense.run(threshold, active, upper, lower, cancel)?;
                self.scanned = self.scanned.saturating_add(scanned);
                return Ok(completion);
            }

            let Some(candidate) = self.search(threshold, active)? else {
                return Ok(Completion::Stuck);
            };

            let looked =
                active.eliminate(candidate.row, candidate.position, upper, lower, workspace)?;
            self.scanned = self.scanned.saturating_add(looked);
        }
        Ok(Completion::Complete)
    }

    fn search(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
    ) -> Result<Option<Candidate>, invariant::Error> {
        let mut best: Option<Candidate> = None;
        self.searched = 0;

        let start = active
            .column_buckets()
            .smallest()
            .min(active.row_buckets().smallest())
            .max(1);
        let end = active
            .column_buckets()
            .largest()
            .max(active.row_buckets().largest());
        let mut saw_any = false;
        for count in start..=end {
            let mut column = active.column_buckets().first(count);
            while let Some(position) = column {
                saw_any = true;
                column = active.column_buckets().next(position);

                let found = self.in_column(threshold, active, position, count)?;
                if found.is_none() {
                    active.park_column(position)?;
                }
                if self.consider(&mut best, found) == Search::Stop {
                    return Ok(best);
                }
            }

            let mut line = active.row_buckets().first(count);
            while let Some(row) = line {
                saw_any = true;
                line = active.row_buckets().next(row);

                let found = self.in_row(threshold, active, row, count)?;
                if found.is_none() {
                    active.park_row(row)?;
                }
                if self.consider(&mut best, found) == Search::Stop {
                    return Ok(best);
                }
            }
            if !saw_any {
                active.advance_smallest(count.saturating_add(1));
            }
        }

        Ok(best)
    }

    // Each row's entry is read through the position's pattern, so a test reads the column alone.
    fn in_column(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        position: index::Position,
        count: u32,
    ) -> Result<Option<Candidate>, invariant::Error> {
        let missing = invariant::Error {
            at: "kernel::in_column",
        };
        let max = active.maximum(position)?;
        let rows = active.column(position).unwrap_or_default();
        self.scanned = self.scanned.saturating_add(1 + rows.len() as u64);

        let mut best: Option<Candidate> = None;
        for &(row, slot) in rows {
            let (value, row_len) = active
                .at_with_row_length(position, (row, slot))
                .ok_or(missing)?;
            if !active::Active::acceptable(value, max, threshold) {
                continue;
            }
            let row_count = u64::from(row_len);
            let candidate = Candidate {
                cost: (row_count - 1) * u64::from(count - 1),
                position,
                row,
            };
            best = Some(best.map_or(candidate, |best| best.min(candidate)));
        }
        Ok(best)
    }

    fn in_row(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        row: index::Row,
        count: u32,
    ) -> Result<Option<Candidate>, invariant::Error> {
        active.know_maxima(row)?;
        let entries = active.row(row).unwrap_or_default();
        self.scanned = self.scanned.saturating_add(1 + entries.len() as u64);

        Ok(entries
            .iter()
            .filter_map(|&(position, value, _)| {
                let max = active.known_maximum(position)?;
                active::Active::acceptable(value, max, threshold).then_some(())?;
                let column_count = u64::from(active.column_length(position)?);

                Some(Candidate {
                    cost: u64::from(count - 1) * (column_count - 1),
                    position,
                    row,
                })
            })
            .min())
    }

    fn consider(&mut self, best: &mut Option<Candidate>, found: Option<Candidate>) -> Search {
        let Some(found) = found else {
            return Search::Continue;
        };

        self.searched += 1;
        if best.is_none_or(|best| found < best) {
            *best = Some(found);
        }

        if best.is_some_and(|best| best.cost == 0) || self.searched >= tolerance::MARKOWITZ_SEARCH {
            Search::Stop
        } else {
            Search::Continue
        }
    }
}

// Reusable contiguous row-major trailing-block LU elimination workspace.
#[derive(Clone, Debug, Default, PartialEq)]
struct DenseBump {
    matrix: Vec<f64>,
    row_ids: Vec<index::Row>,
    col_pos: Vec<index::Position>,
    pos_to_col: Vec<u32>,
}

impl DenseBump {
    fn run(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        upper: &mut upper::Upper,
        lower: &mut eta::Etas,
        cancel: &mut Cancel<'_>,
    ) -> Result<(Completion, u64), invariant::Error> {
        let missing = invariant::Error {
            at: "dense_bump::run",
        };
        let k = active.remaining() as usize;
        if k == 0 {
            return Ok((Completion::Complete, 0));
        }
        let Some(k_sq) = k.checked_mul(k) else {
            return Err(missing);
        };

        self.row_ids.clear();
        self.row_ids.extend(active.live_rows());
        self.col_pos.clear();
        self.col_pos.extend(active.live_columns());
        if self.row_ids.len() != k || self.col_pos.len() != k {
            return Err(missing);
        }

        self.matrix.clear();
        self.matrix.resize(k_sq, 0.0);

        let max_slot = self.col_pos.iter().map(|pos| pos.slot()).max().unwrap_or(0);
        if self.pos_to_col.len() <= max_slot {
            self.pos_to_col.resize(max_slot.saturating_add(1), u32::MAX);
        }
        for (c_idx, &pos) in self.col_pos.iter().enumerate() {
            let slot = self.pos_to_col.get_mut(pos.slot()).ok_or(missing)?;
            *slot = u32::try_from(c_idx).map_err(|_| missing)?;
        }

        let load_res = self.load_from_active(k, active, missing);
        for &pos in &self.col_pos {
            if let Some(slot) = self.pos_to_col.get_mut(pos.slot()) {
                *slot = u32::MAX;
            }
        }
        load_res?;

        let mut scanned = 0_u64;
        for step in 0..k {
            if (step & 63) == 0 && cancel.poll() {
                return Ok((Completion::Cancelled, scanned));
            }
            let (found, step_scanned) = self.find_pivot(step, k, threshold, missing)?;
            scanned = scanned.saturating_add(step_scanned);
            let Some((best_r, best_c)) = found else {
                return Ok((Completion::Stuck, scanned));
            };

            self.swap_lines(step, best_r, best_c, k, missing)?;
            let piv_row_id = *self.row_ids.get(step).ok_or(missing)?;
            let piv_col_pos = *self.col_pos.get(step).ok_or(missing)?;
            let piv_val = *self.matrix.get(step * k + step).ok_or(missing)?;

            upper.pivot(piv_row_id, piv_col_pos, piv_val)?;
            self.emit_upper_row(step, k, piv_row_id, upper, missing)?;
            self.eliminate_step(step, k, piv_row_id, piv_val, lower, missing)?;
            active.retire_line(piv_row_id, piv_col_pos)?;
        }

        Ok((Completion::Complete, scanned))
    }

    fn load_from_active(
        &mut self,
        k: usize,
        active: &active::Active,
        missing: invariant::Error,
    ) -> Result<(), invariant::Error> {
        for (r_idx, &row_id) in self.row_ids.iter().enumerate() {
            let entries = active.row(row_id).ok_or(missing)?;
            let row_slice = self
                .matrix
                .get_mut(r_idx * k..r_idx * k + k)
                .ok_or(missing)?;

            for &(pos, value, _) in entries {
                if value.abs() < tolerance::ZERO {
                    continue;
                }
                let c_u32 = *self.pos_to_col.get(pos.slot()).ok_or(missing)?;
                let c_idx = usize::try_from(c_u32).map_err(|_| missing)?;
                *row_slice.get_mut(c_idx).ok_or(missing)? = value;
            }
        }
        Ok(())
    }

    // Partial pivoting on the leading nonzero column whose maximum also meets the rowwise
    // Markowitz threshold (`|piv| >= threshold * row_max`), falling back to the global maximum
    // entry in the remaining trailing block when no column passes immediately.
    fn find_pivot(
        &self,
        step: usize,
        k: usize,
        threshold: f64,
        missing: invariant::Error,
    ) -> Result<(Option<(usize, usize)>, u64), invariant::Error> {
        let mut scanned = 0_u64;
        let mut fallback: Option<(f64, index::Row, index::Position, usize, usize)> = None;
        for c in step..k {
            let mut best: Option<(f64, index::Row, usize)> = None;
            for r in step..k {
                let abs_val = self.matrix.get(r * k + c).ok_or(missing)?.abs();
                scanned = scanned.saturating_add(1);
                if !abs_val.is_finite() || abs_val < tolerance::LU_PIVOT_ABSOLUTE {
                    continue;
                }
                let row_id = *self.row_ids.get(r).ok_or(missing)?;
                let better = match best {
                    None => true,
                    Some((b_abs, b_id, _)) => {
                        abs_val > b_abs || (abs_val == b_abs && row_id < b_id)
                    }
                };
                if better {
                    best = Some((abs_val, row_id, r));
                }
            }
            let Some((col_max, best_row_id, best_r)) = best else {
                continue;
            };
            let row_slice = self
                .matrix
                .get(best_r * k + step..best_r * k + k)
                .ok_or(missing)?;
            let mut row_max = col_max;
            let mut row_finite = true;
            for &v in row_slice {
                let a = v.abs();
                if !a.is_finite() {
                    row_finite = false;
                    break;
                }
                if a > row_max {
                    row_max = a;
                }
            }
            scanned = scanned.saturating_add((k - step) as u64);
            if !row_finite {
                return Ok((None, scanned));
            }
            if col_max >= threshold * row_max {
                return Ok((Some((best_r, c)), scanned));
            }
            let col_pos = *self.col_pos.get(c).ok_or(missing)?;
            let better_fb = match fallback {
                None => true,
                Some((f_abs, f_id, f_pos, _, _)) => {
                    col_max > f_abs || (col_max == f_abs && (best_row_id, col_pos) < (f_id, f_pos))
                }
            };
            if better_fb {
                fallback = Some((col_max, best_row_id, col_pos, best_r, c));
            }
        }
        Ok((fallback.map(|(_, _, _, r, c)| (r, c)), scanned))
    }

    fn swap_lines(
        &mut self,
        step: usize,
        best_r: usize,
        best_c: usize,
        k: usize,
        missing: invariant::Error,
    ) -> Result<(), invariant::Error> {
        if best_r != step {
            let (lo, hi) = if step < best_r {
                (step, best_r)
            } else {
                (best_r, step)
            };
            let (head, tail) = self.matrix.split_at_mut(hi * k);
            let slice_a = head.get_mut(lo * k + step..lo * k + k).ok_or(missing)?;
            let slice_b = tail.get_mut(step..k).ok_or(missing)?;
            slice_a.swap_with_slice(slice_b);

            let (r_head, r_tail) = self.row_ids.split_at_mut(hi);
            if let (Some(a), Some(b)) = (r_head.get_mut(lo), r_tail.first_mut()) {
                std::mem::swap(a, b);
            }
        }
        if best_c != step {
            let (lo, hi) = if step < best_c {
                (step, best_c)
            } else {
                (best_c, step)
            };
            for row in self
                .matrix
                .get_mut(step * k..k * k)
                .ok_or(missing)?
                .chunks_exact_mut(k)
            {
                let (left, right) = row.split_at_mut(hi);
                if let (Some(a), Some(b)) = (left.get_mut(lo), right.first_mut()) {
                    std::mem::swap(a, b);
                }
            }
            let (p_head, p_tail) = self.col_pos.split_at_mut(hi);
            if let (Some(a), Some(b)) = (p_head.get_mut(lo), p_tail.first_mut()) {
                std::mem::swap(a, b);
            }
        }
        Ok(())
    }

    fn emit_upper_row(
        &self,
        step: usize,
        k: usize,
        piv_row_id: index::Row,
        upper: &mut upper::Upper,
        missing: invariant::Error,
    ) -> Result<(), invariant::Error> {
        let piv_slice = self
            .matrix
            .get(step * k + step + 1..step * k + k)
            .ok_or(missing)?;
        let pos_tail = self.col_pos.get(step + 1..k).ok_or(missing)?;

        for (&val, &col_pos) in piv_slice.iter().zip(pos_tail) {
            if val.abs() >= tolerance::ZERO {
                upper.push(piv_row_id, col_pos, val)?;
            }
        }
        Ok(())
    }

    fn eliminate_step(
        &mut self,
        step: usize,
        k: usize,
        piv_row_id: index::Row,
        piv_val: f64,
        lower: &mut eta::Etas,
        missing: invariant::Error,
    ) -> Result<(), invariant::Error> {
        let tail_start = (step + 1) * k;
        let (piv_block, rest_rows) = self.matrix.split_at_mut(tail_start);
        let piv_tail = piv_block
            .get(step * k + step + 1..step * k + k)
            .ok_or(missing)?;

        for (offset, dst_row) in rest_rows.chunks_exact_mut(k).enumerate() {
            let r = step + 1 + offset;
            let entry_slot = dst_row.get_mut(step).ok_or(missing)?;
            let entry = *entry_slot;
            *entry_slot = 0.0;
            if entry.abs() < tolerance::ZERO {
                continue;
            }

            let mult = entry / piv_val;
            let row_id = *self.row_ids.get(r).ok_or(missing)?;
            lower.push(row_id, mult);

            let dst_tail = dst_row.get_mut(step + 1..k).ok_or(missing)?;
            for (dst_val, &piv_val) in dst_tail.iter_mut().zip(piv_tail) {
                *dst_val -= mult * piv_val;
            }
        }
        lower.finish(piv_row_id)
    }
}
