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

use milp_core::clock;
use milp_core::index::{self, Key as _};

use crate::factor::{active, elimination_dense, eta, submatrix, upper};
use crate::{policy, session};
use crate::{slot, sparse};

#[inline]
fn cancelled(cancel: Option<&clock::CancelToken>) -> bool {
    clock::CancelToken::any_cancelled(cancel)
}

pub(super) struct Cancel<'a> {
    flag: Option<&'a clock::CancelToken>,
}

impl Cancel<'_> {
    #[inline]
    pub(super) fn poll(&mut self) -> bool {
        cancelled(self.flag)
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
    shape: Shape,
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
    pub(crate) fn new(rows: u32, structurals: u32, dense_bump: policy::DenseBump) -> Elimination {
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
            shape: Shape::default(),
        }
    }

    pub(crate) fn dense_bump(&self) -> policy::DenseBump {
        self.kernel.dense_bump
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
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Completion, session::InvariantError> {
        if cancelled(cancel) {
            return Ok(Completion::Cancelled);
        }
        let missing = session::InvariantError {
            at: "elimination::run",
        };

        upper.reset(self.rows);
        self.active.reset(self.rows);

        self.placement.fill(self.rows, Placement::Active);
        for (position, &var) in basic.iter() {
            if let Some(row) = self.logical(var) {
                let placed = self.placement.get_mut(row).ok_or(missing)?;
                if *placed == Placement::Logical {
                    return Err(session::InvariantError {
                        at: "elimination::run duplicate logical",
                    });
                }
                *placed = Placement::Logical;
                upper.pivot(row, position, -1.0)?;
            }
        }

        self.lay_out(basic, matrix, upper)?;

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

        let mut cancel = Cancel { flag: cancel };
        if self.prepass.run(
            self.rows,
            basic,
            threshold,
            &mut self.active,
            (upper, lower),
            &mut cancel,
        )? == Completion::Cancelled
        {
            return Ok(Completion::Cancelled);
        }
        if self.active.remaining() == 0 {
            return Ok(Completion::Complete);
        }
        self.kernel.run(
            threshold,
            &mut self.active,
            (upper, lower),
            &mut self.workspace,
            &mut cancel,
        )
    }

    // Counts the entries the basis loads into each line of U and of the active submatrix, and
    // reserves them. A structural's U column is given room for all its entries: those its active
    // part does not leave in L end up there too.
    fn lay_out(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        upper: &mut upper::Upper,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "elimination::lay_out",
        };
        self.shape.reset(self.rows);
        for (position, &var) in basic.iter() {
            if self.logical(var).is_some() {
                continue;
            }
            let column = u32::try_from(var.slot()).map_err(|_| missing)?;
            let (mut logical, mut active) = (0_u32, 0_u32);
            for (row, value) in matrix.line(column).ok_or(missing)? {
                if value == 0.0 {
                    continue;
                }
                match self.placement.get(row).ok_or(missing)? {
                    Placement::Logical => {
                        *self.shape.upper_rows.get_mut(row).ok_or(missing)? += 1;
                        logical += 1;
                    }
                    Placement::Active => {
                        *self.shape.active_rows.get_mut(row).ok_or(missing)? += 1;
                        *self.shape.upper_rows.get_mut(row).ok_or(missing)? += 1;
                        active += 1;
                    }
                }
            }
            *self.shape.active_columns.get_mut(position).ok_or(missing)? = active;
            *self.shape.upper_columns.get_mut(position).ok_or(missing)? = logical + active;
        }
        self.active
            .lay_out(&self.shape.active_rows, &self.shape.active_columns)?;
        upper.lay_out(&self.shape.upper_rows, &self.shape.upper_columns)
    }

    // Each row left unpivoted takes the place of a remaining position with its own logical.
    pub(crate) fn repair(
        &self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        replacements: &mut Vec<(slot::Position, slot::Var)>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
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

// How many entries the basis loads into each line of U and of the active submatrix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Shape {
    upper_rows: index::Vec<slot::Row, u32>,
    upper_columns: index::Vec<slot::Position, u32>,
    active_rows: index::Vec<slot::Row, u32>,
    active_columns: index::Vec<slot::Position, u32>,
}

impl Shape {
    fn reset(&mut self, size: u32) {
        self.upper_rows.fill(size, 0);
        self.upper_columns.fill(size, 0);
        self.active_rows.fill(size, 0);
        self.active_columns.fill(size, 0);
    }
}

// Row and column singleton passes before the Markowitz kernel.
#[derive(Clone, Debug, PartialEq)]
struct Prepass {
    columns: Vec<(slot::Var, slot::Position)>,
    rows: Vec<slot::Row>,
    batch: Vec<(slot::Row, slot::Position, f64)>,
    seen_rows: Vec<u32>,
    seen_gen: u32,
}

impl Prepass {
    fn new() -> Prepass {
        Prepass {
            columns: Vec::new(),
            rows: Vec::new(),
            batch: Vec::new(),
            seen_rows: Vec::new(),
            seen_gen: 0,
        }
    }

    fn next_seen_generation(&mut self, rows: u32) -> u32 {
        let needed = rows as usize;
        if self.seen_rows.len() < needed {
            self.seen_rows.resize(needed, 0);
        }
        let next = self.seen_gen.wrapping_add(1);
        if next == 0 {
            if let Some(prefix) = self.seen_rows.get_mut(..needed) {
                prefix.fill(0);
            }
            self.seen_gen = 1;
        } else {
            self.seen_gen = next;
        }
        self.seen_gen
    }

    fn run(
        &mut self,
        rows: u32,
        basic: &index::Vec<slot::Position, slot::Var>,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, session::InvariantError> {
        if self.column_singletons(rows, basic, active, upper, cancel)? == Completion::Cancelled {
            return Ok(Completion::Cancelled);
        }
        self.row_singletons(threshold, active, (upper, lower), cancel)
    }

    fn column_singletons(
        &mut self,
        rows: u32,
        basic: &index::Vec<slot::Position, slot::Var>,
        active: &mut active::Active,
        upper: &mut upper::Upper,
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, session::InvariantError> {
        let missing = session::InvariantError {
            at: "prepass::column_singletons",
        };
        self.columns.clear();
        for position in active.live_columns() {
            if active.column_length(position) == Some(1) {
                self.columns
                    .push((*basic.get(position).ok_or(missing)?, position));
            }
        }
        // Columns in the model order, because the queue pops its first entries before the later
        // ones add to it.
        self.columns.sort_unstable_by_key(|&(var, _)| var);

        let mut head = 0;
        let mut steps = 0_u32;
        while head < self.columns.len() {
            let wave_end = self.columns.len();
            let generation = self.next_seen_generation(rows);
            self.batch.clear();
            while head < wave_end {
                let &(_, position) = self.columns.get(head).ok_or(missing)?;
                head += 1;
                if (steps & 63) == 0 && cancel.poll() {
                    return Ok(Completion::Cancelled);
                }
                steps = steps.wrapping_add(1);

                let Some(&[(row, slot)]) = active.column(position) else {
                    continue;
                };
                if !active.column_live(position) {
                    continue;
                }
                let Some(seen) = self.seen_rows.get_mut(row.slot()) else {
                    return Err(missing);
                };
                if *seen == generation {
                    continue;
                }
                let Some(value) = active.at(position, (row, slot)) else {
                    continue;
                };
                if !value.is_finite() || value.abs() < policy::LU_PIVOT_ABSOLUTE {
                    continue;
                }
                *seen = generation;
                self.batch.push((row, position, value));
            }

            let mut batch = std::mem::take(&mut self.batch);
            for &(row, position, value) in &batch {
                if (steps & 63) == 0 && cancel.poll() {
                    batch.clear();
                    self.batch = batch;
                    return Ok(Completion::Cancelled);
                }
                steps = steps.wrapping_add(1);

                active.eliminate_column_singleton(row, position, value, upper)?;
                for &column in active.touched_columns() {
                    if active.column_live(column) && active.column_length(column) == Some(1) {
                        self.columns
                            .push((*basic.get(column).ok_or(missing)?, column));
                    }
                }
            }
            batch.clear();
            self.batch = batch;
        }
        Ok(Completion::Complete)
    }

    fn row_singletons(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        (upper, lower): (&mut upper::Upper, &mut eta::Etas),
        cancel: &mut Cancel<'_>,
    ) -> Result<Completion, session::InvariantError> {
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

            let Some(&[(value, position, _)]) = active.row(row) else {
                continue;
            };
            if !active.row_live(row)
                || !active::Active::acceptable(value, active.maximum(position)?, threshold)
            {
                continue;
            }

            active.eliminate_row_singleton(row, position, value, upper, lower)?;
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
    dense_bump: policy::DenseBump,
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
    fn new(dense_bump: policy::DenseBump) -> Kernel {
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

    fn stage(&self, _threshold: f64, active: &active::Active) -> EliminationStage {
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
    ) -> Result<Completion, session::InvariantError> {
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
    ) -> Result<Option<Candidate>, session::InvariantError> {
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
    ) -> Result<Option<Candidate>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "kernel::in_column",
        };
        let max = active.maximum(position)?;
        let rows = active.column(position).ok_or(missing)?;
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
    ) -> Result<Option<Candidate>, session::InvariantError> {
        active.know_maxima(row)?;
        let entries = active.row(row).ok_or(session::InvariantError {
            at: "kernel::in_row",
        })?;
        self.scanned = self.scanned.saturating_add(1 + entries.len() as u64);

        Ok(entries
            .iter()
            .filter_map(|&(value, position, _)| {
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

        if best.is_some_and(|best| best.cost == 0) || self.searched >= policy::MARKOWITZ_SEARCH {
            Search::Stop
        } else {
            Search::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::{self, Key as _};

    use crate::factor::{active, eta, upper};
    use crate::slot;

    #[test]
    fn column_singletons_rejects_non_finite_pivot_values() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut act = active::Active::new();
            act.reset(1);
            let r0 = slot::Row::from_slot(0);
            let p0 = slot::Position::from_slot(0);
            act.insert(r0, p0, bad).expect("insert");
            act.activate(r0, p0).expect("activate");
            act.sort().expect("sort");

            let mut basic = index::Vec::new();
            basic.fill(1, slot::Var::from_slot(0));
            let mut u = upper::Upper::new();
            u.reset(1);
            let mut _l = eta::Etas::new();
            let mut pre = super::Prepass::new();
            let mut cancel = super::Cancel { flag: None };
            let status = pre
                .column_singletons(1, &basic, &mut act, &mut u, &mut cancel)
                .expect("column_singletons");
            assert_eq!(status, super::Completion::Complete);
            assert_eq!(
                act.remaining(),
                1,
                "non-finite pivot {bad} must not be eliminated"
            );
        }
    }
}
