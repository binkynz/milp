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

use crate::engine::{self, tolerance};
use crate::factor::{active, elimination_dense, eta, submatrix, upper};
use crate::index::{self, Key as _};
use crate::{slot, sparse};

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

pub(super) struct Cancel<'a> {
    flag: Option<&'a AtomicBool>,
    #[cfg(test)]
    trip: &'a mut CancelTrip,
}

impl Cancel<'_> {
    #[inline]
    pub(super) fn poll(&mut self) -> bool {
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
    placement: index::Vec<slot::Row, Placement>,
    #[cfg(test)]
    trip: CancelTrip,
}

// How a factorisation attempt ended: every row pivoted, the kernel ran out of acceptable pivots
// and the rows left need repair, or cooperative cancellation triggered mid-elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Completion {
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
    pub(crate) fn new(
        rows: u32,
        structurals: u32,
        dense_bump: tolerance::DenseBump,
    ) -> Elimination {
        let mut workspace = submatrix::Workspace::new();
        workspace.reset(rows);

        Elimination {
            rows,
            structurals,
            active: active::Active::new(),
            prepass: Prepass::new(),
            kernel: Kernel::new(dense_bump),
            workspace,
            placement: index::Vec::new(),
            #[cfg(test)]
            trip: CancelTrip::default(),
        }
    }

    pub(crate) fn dense_bump(&self) -> tolerance::DenseBump {
        self.kernel.dense_bump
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
        basic: &index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
    ) -> bool {
        basic.count() == self.rows && matrix.count() == self.structurals
    }

    // Logicals pivot on their own row first; the structurals go to the singleton passes and then
    // the kernel.
    pub(crate) fn run(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        threshold: f64,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        cancel: Option<&AtomicBool>,
    ) -> Result<Completion, engine::InvariantError> {
        #[cfg(test)]
        if self.trip.poll(cancel) {
            return Ok(Completion::Cancelled);
        }
        #[cfg(not(test))]
        if cancelled(cancel) {
            return Ok(Completion::Cancelled);
        }
        let missing = engine::InvariantError {
            at: "elimination::run",
        };

        upper.reset(self.rows);
        self.active.reset(self.rows);

        self.placement.fill(self.rows, Placement::Active);
        for (position, &var) in basic.iter() {
            if let Some(row) = self.logical(var) {
                let placed = self.placement.get_mut(row).ok_or(missing)?;
                if *placed == Placement::Logical {
                    return Err(engine::InvariantError {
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
        basic: &mut index::Vec<slot::Position, slot::Var>,
        replacements: &mut Vec<(slot::Position, slot::Var)>,
    ) -> Result<(), engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "elimination::repair",
        };

        for (row, position) in self.active.live_rows().zip(self.active.live_columns()) {
            let logical = u32::try_from(row.slot())
                .ok()
                .and_then(|row| row.checked_add(self.structurals))
                .ok_or(missing)?;
            let slot = basic.get_mut(position).ok_or(missing)?;

            replacements.push((position, *slot));
            *slot = slot::Var::from_slot(logical);
        }
        Ok(())
    }

    fn logical(&self, var: slot::Var) -> Option<slot::Row> {
        let slot = u32::try_from(var.slot()).ok()?;

        slot.checked_sub(self.structurals)
            .filter(|&row| row < self.rows)
            .map(slot::Row::from_slot)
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
    columns: Vec<(slot::Var, slot::Position)>,
    rows: Vec<slot::Row>,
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
        basic: &index::Vec<slot::Position, slot::Var>,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, engine::InvariantError> {
        if self.column_singletons(basic, active, (upper, lower), workspace, cancel)?
            == Completion::Cancelled
        {
            return Ok(Completion::Cancelled);
        }
        self.row_singletons(threshold, active, (upper, lower), workspace, cancel)
    }

    fn column_singletons(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        workspace: &mut submatrix::Workspace,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, engine::InvariantError> {
        let missing = engine::InvariantError {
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
    ) -> Result<Completion, engine::InvariantError> {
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
// trailing block reaches the configured density gate.
#[derive(Clone, Debug, Default, PartialEq)]
struct Kernel {
    searched: u32,
    scanned: u64,
    dense_bump: tolerance::DenseBump,
    dense: elimination_dense::DenseBump,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    cost: u64,
    position: slot::Position,
    row: slot::Row,
}

// Whether the Markowitz search has seen enough candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Search {
    Continue,
    Stop,
}

impl Kernel {
    fn new(dense_bump: tolerance::DenseBump) -> Kernel {
        Kernel {
            searched: 0,
            scanned: 0,
            dense_bump,
            dense: elimination_dense::DenseBump::default(),
        }
    }

    // Lines and entries the searches have looked at since the last call.
    fn take_scanned(&mut self) -> u64 {
        std::mem::take(&mut self.scanned)
    }

    fn stage(&self, threshold: f64, active: &active::Active) -> EliminationStage {
        if threshold > 0.25 {
            return EliminationStage::Sparse;
        }
        let rem = u64::from(active.remaining());
        if rem < u64::from(self.dense_bump.tile_cap) || rem > u64::from(self.dense_bump.max_rows) {
            return EliminationStage::Sparse;
        }
        if self.dense_bump.density.meets(active.nonzeros(), rem) {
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
    ) -> Result<Completion, engine::InvariantError> {
        let mut steps = 0_u32;
        while active.remaining() > 0 {
            if (steps & 63) == 0 && cancel.poll() {
                return Ok(Completion::Cancelled);
            }
            steps = steps.wrapping_add(1);

            if self.stage(threshold, active) == EliminationStage::Dense {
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
    ) -> Result<Option<Candidate>, engine::InvariantError> {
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
        position: slot::Position,
        count: u32,
    ) -> Result<Option<Candidate>, engine::InvariantError> {
        let missing = engine::InvariantError {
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
        row: slot::Row,
        count: u32,
    ) -> Result<Option<Candidate>, engine::InvariantError> {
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
