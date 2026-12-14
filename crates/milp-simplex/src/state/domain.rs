//! Store exact integer and scaled variable boxes beside per-variable strict primal allowances and deactivate rows by widening their logical's box to the activity range so rows leave without renumbering.

use std::collections::BTreeMap;

use crate::index::{self, Key as _};
use crate::model::{self, builder, column, row};
use crate::sparse::bitmap;
use crate::state::partition;
use crate::{counter, scale, session, slot};

// Each variable's box in model units, and the same box in the scaled units the iterations use.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Domain {
    boxes: index::Vec<slot::Var, column::Bounds>,
    scaled: index::Vec<slot::Var, Scaled>,
    // What the strict primal tolerance multiplies the loose one by, per variable.
    strict: index::Vec<slot::Var, f64>,
    // One bit per fixed variable (`scaled.lower == scaled.upper`), kept in lockstep with `scaled`.
    fixed: bitmap::Bitmap,
    fixed_count: u32,
    // One bit per variable whose lower and upper endpoints remain full steering stand-ins.
    steered_both: bitmap::Bitmap,
    steered_both_count: u32,
    steered_both_boxes: BTreeMap<slot::Var, column::Bounds>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scaled {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

// The primal tolerance a basic's value is held to, in its scaled units. Loose applies the one
// tolerance to every variable, which the column scales loosen with the box in model units;
// Strict multiplies it by each variable's own factor, which caps that loosening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Allowance {
    Loose(f64),
    Strict(f64),
}

// The rows taken out of the problem without removing them. A deactivated row's logical is boxed
// by the row's activity range over the model's boxes, which every point within those boxes
// meets, so the row constrains nothing; its own box is kept here until it is reactivated, and a
// box change that undo restores lands here instead of on the logical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rows {
    saved: index::Vec<slot::Row, Option<column::Bounds>>,
    structurals: u32,
    deactivated: u32,
}

impl Domain {
    pub(crate) fn new(model: &model::Model, scaling: &scale::Scaling) -> Domain {
        let mut boxes: index::Vec<slot::Var, column::Bounds> = index::Vec::new();
        let mut scaled = index::Vec::new();
        let mut strict = index::Vec::new();
        let total = u32::try_from(
            model
                .boxes()
                .values()
                .len()
                .saturating_add(model.ranges().values().len()),
        )
        .unwrap_or(u32::MAX);
        let mut fixed = bitmap::Bitmap::new(total);
        let mut fixed_count = 0_u32;
        let mut steered_both = bitmap::Bitmap::new(total);
        let mut steered_both_count = 0_u32;
        let mut steered_both_boxes = BTreeMap::new();

        for (var, &bounds) in model.boxes().iter() {
            let factor = scaling.box_factor(var);
            let lower = bounds.lower() as f64 * factor;
            let upper = bounds.upper() as f64 * factor;
            let bit = u32::try_from(var.slot()).unwrap_or(u32::MAX);

            boxes.push(bounds);
            scaled.push(Scaled { lower, upper });
            strict.push(scaling.strict(var));
            if lower == upper && fixed.insert(bit) {
                fixed_count = fixed_count.saturating_add(1);
            }
            let steering = model.steering_of(var);
            if steering.lower.is_steering()
                && steering.upper.is_steering()
                && steered_both.insert(bit)
            {
                steered_both_count = steered_both_count.saturating_add(1);
                steered_both_boxes.insert(var, bounds);
            }
        }
        for (row, &range) in model.ranges().iter() {
            let factor = scaling.factor(row).unwrap_or(1.0);
            let lower = range.lower() as f64 * factor;
            let upper = range.upper() as f64 * factor;

            let var = boxes.push(range.bounds());
            let bit = u32::try_from(var.slot()).unwrap_or(u32::MAX);
            scaled.push(Scaled { lower, upper });
            strict.push(
                scaling
                    .logical_of(row)
                    .map_or(1.0, |var| scaling.strict(var)),
            );
            if lower == upper && fixed.insert(bit) {
                fixed_count = fixed_count.saturating_add(1);
            }
            let steering = range.steering();
            if steering.lower.is_steering()
                && steering.upper.is_steering()
                && steered_both.insert(bit)
            {
                steered_both_count = steered_both_count.saturating_add(1);
                steered_both_boxes.insert(var, range.bounds());
            }
        }

        Domain {
            boxes,
            scaled,
            strict,
            fixed,
            fixed_count,
            steered_both,
            steered_both_count,
            steered_both_boxes,
        }
    }

    pub(crate) fn scaled_slice(&self) -> &[Scaled] {
        self.scaled.values()
    }

    pub(crate) fn fixed_bitmap(&self) -> (&bitmap::Bitmap, u32) {
        (&self.fixed, self.fixed_count)
    }

    pub(crate) fn strict_slice(&self) -> &[f64] {
        self.strict.values()
    }

    pub(crate) fn get(&self, var: slot::Var) -> Result<(f64, f64), session::InvariantError> {
        self.scaled
            .get(var)
            .map(|scaled| (scaled.lower, scaled.upper))
            .ok_or(session::InvariantError { at: "domain::get" })
    }

    pub(crate) fn bounds(&self, var: slot::Var) -> Result<column::Bounds, session::InvariantError> {
        self.boxes.get(var).copied().ok_or(session::InvariantError {
            at: "domain::bounds",
        })
    }

    // `factor` is the variable's box scale: its row's for a logical, its column's for a structural.
    // The scaled box is computed exactly as `new` computes it, so restoring a box restores its bits.
    pub(crate) fn set(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
        factor: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "domain::set" };
        let (low, high) = (bounds.lower(), bounds.upper());

        *self.boxes.get_mut(var).ok_or(missing)? = bounds;
        let scaled = self.scaled.get_mut(var).ok_or(missing)?;
        let was_fixed = scaled.lower == scaled.upper;
        scaled.lower = low as f64 * factor;
        scaled.upper = high as f64 * factor;
        let is_fixed = scaled.lower == scaled.upper;
        if was_fixed != is_fixed {
            let bit = u32::try_from(var.slot()).map_err(|_| missing)?;
            if is_fixed {
                if self.fixed.insert(bit) {
                    self.fixed_count = self.fixed_count.saturating_add(1);
                }
            } else {
                self.fixed.remove(bit);
                self.fixed_count = self.fixed_count.saturating_sub(1);
            }
        }
        if let Some(&orig) = self.steered_both_boxes.get(&var) {
            let bit = u32::try_from(var.slot()).map_err(|_| missing)?;
            if bounds == orig {
                if self.steered_both.insert(bit) {
                    self.steered_both_count = self.steered_both_count.saturating_add(1);
                }
            } else if self.steered_both.contains(bit) {
                self.steered_both.remove(bit);
                self.steered_both_count = self.steered_both_count.saturating_sub(1);
            }
        }
        Ok(())
    }

    // The box of a new row's logical, after every variable there is; returns that variable.
    pub(crate) fn append(&mut self, bounds: column::Bounds, factor: f64, strict: f64) -> slot::Var {
        let (low, high) = (bounds.lower(), bounds.upper());
        let lower = low as f64 * factor;
        let upper = high as f64 * factor;

        self.strict.push(strict);
        self.scaled.push(Scaled { lower, upper });
        let var = self.boxes.push(bounds);
        let size = u32::try_from(self.boxes.values().len()).unwrap_or(u32::MAX);
        self.fixed.reserve(size);
        self.steered_both.reserve(size);
        if lower == upper
            && self
                .fixed
                .insert(u32::try_from(var.slot()).unwrap_or(u32::MAX))
        {
            self.fixed_count = self.fixed_count.saturating_add(1);
        }
        var
    }

    /// Returns `true` when `var` is doubly-steered (`[-2^53, +2^53]`) and `value` lies strictly in
    /// its interior rather than resting on a stand-in endpoint.
    #[inline]
    pub(crate) fn is_free_interior(&self, var: slot::Var, value: f64) -> bool {
        if self.steered_both_count == 0 || !value.is_finite() {
            return false;
        }
        let Ok(bit) = u32::try_from(var.slot()) else {
            return false;
        };
        if !self.steered_both.contains(bit) {
            return false;
        }
        let Ok((low, up)) = self.get(var) else {
            return false;
        };
        let span = up - low;
        span.is_finite() && span > 0.0 && (value - low) > 0.1 * span && (up - value) > 0.1 * span
    }

    pub(crate) fn fixed(&self, var: slot::Var) -> Result<bool, session::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(lower == upper)
    }

    // The value a nonbasic with this status rests at; None for a basic.
    pub(crate) fn rest(
        &self,
        var: slot::Var,
        status: partition::Status,
    ) -> Result<Option<f64>, session::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(match status {
            partition::Status::Lower => Some(lower),
            partition::Status::Upper => Some(upper),
            partition::Status::Basic(_) => None,
        })
    }

    pub(crate) fn violation_with(bounds: Scaled, value: f64, tolerance: f64) -> f64 {
        if !value.is_finite() {
            f64::NAN
        } else if value > bounds.upper + tolerance {
            value - bounds.upper
        } else if value < bounds.lower - tolerance {
            value - bounds.lower
        } else {
            0.0
        }
    }

    pub(crate) fn scaled_tolerance(
        &self,
        var: slot::Var,
        allowance: Allowance,
    ) -> Result<f64, session::InvariantError> {
        match allowance {
            Allowance::Loose(tolerance) => Ok(tolerance),
            Allowance::Strict(tolerance) => self
                .strict
                .get(var)
                .copied()
                .map(|factor| tolerance * factor)
                .ok_or(session::InvariantError {
                    at: "domain::scaled_tolerance",
                }),
        }
    }

    // Signed distance beyond the violated bound, 0 within the tolerance. A value that is not
    // finite is never within its bounds, so it comes back as NaN rather than as feasible.
    pub(crate) fn violation(
        &self,
        var: slot::Var,
        value: f64,
        allowance: Allowance,
    ) -> Result<f64, session::InvariantError> {
        let &bounds = self
            .scaled
            .get(var)
            .ok_or(session::InvariantError { at: "domain::get" })?;
        let tolerance = self.scaled_tolerance(var, allowance)?;

        Ok(Domain::violation_with(bounds, value, tolerance))
    }

    // The change in x_j if a nonbasic with this status moved to its other bound.
    pub(crate) fn flip(
        &self,
        var: slot::Var,
        status: partition::Status,
    ) -> Result<f64, session::InvariantError> {
        let (lower, upper) = self.get(var)?;

        match status {
            partition::Status::Lower => Ok(upper - lower),
            partition::Status::Upper => Ok(lower - upper),
            partition::Status::Basic(_) => Err(session::InvariantError {
                at: "domain::flip on a basic",
            }),
        }
    }

    // The bound nearer to `value`, the lower one on a tie.
    pub(crate) fn nearer(
        &self,
        var: slot::Var,
        value: f64,
    ) -> Result<partition::Status, session::InvariantError> {
        let (lower, upper) = self.get(var)?;

        Ok(if (value - lower).abs() <= (upper - value).abs() {
            partition::Status::Lower
        } else {
            partition::Status::Upper
        })
    }

    pub(crate) fn boxes(&self) -> &index::Vec<slot::Var, column::Bounds> {
        &self.boxes
    }

    // The entries a copy of the domain writes: each variable's box, scaled box and strict factor.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.boxes.len(), self.scaled.len(), self.strict.len()])
    }
}

impl Rows {
    pub(crate) fn new(structurals: u32, rows: u32) -> Rows {
        let mut saved = index::Vec::new();
        saved.fill(rows, None);

        Rows {
            saved,
            structurals,
            deactivated: 0,
        }
    }

    // The entries a copy of the deactivated rows' record writes: one per row.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.saved.len()])
    }

    pub(crate) fn append(&mut self) {
        self.saved.push(None);
    }

    pub(crate) fn any(&self) -> bool {
        self.deactivated != 0
    }

    pub(crate) fn deactivated(&self, row: slot::Row) -> bool {
        self.saved.get(row).is_some_and(Option::is_some)
    }

    // The saved box of a deactivated row's logical; None for any other variable.
    pub(crate) fn saved(&self, var: slot::Var) -> Option<column::Bounds> {
        self.row(var)
            .and_then(|row| self.saved.get(row).copied().flatten())
    }

    // Whether pricing passes over the basic at this position: only a deactivated row's logical.
    pub(crate) fn excludes(
        &self,
        partition: &partition::Partition,
        position: slot::Position,
    ) -> bool {
        self.any()
            && partition
                .basic_at(position)
                .is_ok_and(|var| self.saved(var).is_some())
    }

    // Each row's entry with a deactivated row's set to zero, so no proof leans on that row. With
    // none deactivated, no row is looked up and every value passes through untouched.
    pub(crate) fn zeroed<'r>(
        &'r self,
        values: impl Iterator<Item = f64> + Clone + 'r,
    ) -> impl Iterator<Item = f64> + Clone + 'r {
        let any = self.any();

        (0_u32..).zip(values).map(move |(row, value)| {
            if any && self.deactivated(slot::Row::from_slot(row)) {
                0.0
            } else {
                value
            }
        })
    }

    // The box that frees a row: its activity range over the model's boxes, a side a steering
    // side contributes to saturated at the limit. The row's dual is zeroed while it is
    // deactivated, so no proof reads that box.
    pub(crate) fn activity(
        model: &model::Model,
        row: row::Id,
    ) -> Result<column::Bounds, row::DeactivationError> {
        let unrepresentable = row::DeactivationError::Unrepresentable { row };
        let line = model
            .by_row()
            .line(row.get())
            .ok_or(row::DeactivationError::UnknownRow(row))?;
        let boxes = model.boxes();
        let terms = line
            .map(|(var, value)| {
                boxes
                    .get(var)
                    .map(|&bounds| (value, bounds, model.steering_of(var)))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(session::InvariantError {
                at: "rows::activity",
            })?;
        let activity = builder::activity::Activity::of(terms);
        if !activity.representable() {
            return Err(unrepresentable);
        }

        activity
            .saturated()
            .map(|clipped| clipped.bounds())
            .ok_or(unrepresentable)
    }

    pub(crate) fn deactivate(
        &mut self,
        row: slot::Row,
        bounds: column::Bounds,
    ) -> Result<(), session::InvariantError> {
        let saved = self.saved.get_mut(row).ok_or(session::InvariantError {
            at: "rows::deactivate",
        })?;
        if saved.replace(bounds).is_none() {
            self.deactivated = self.deactivated.saturating_add(1);
        }
        Ok(())
    }

    // The row's own box, which it is active with again; None if it was not deactivated.
    pub(crate) fn reactivate(
        &mut self,
        row: slot::Row,
    ) -> Result<Option<column::Bounds>, session::InvariantError> {
        let saved = self.saved.get_mut(row).ok_or(session::InvariantError {
            at: "rows::reactivate",
        })?;
        let bounds = saved.take();
        if bounds.is_some() {
            self.deactivated = self.deactivated.saturating_sub(1);
        }
        Ok(bounds)
    }

    // A deactivated logical's box as an undo restores it, kept until the row is active again.
    pub(crate) fn keep(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "rows::keep" };
        let row = self.row(var).ok_or(missing)?;
        let saved = self.saved.get_mut(row).ok_or(missing)?;
        if saved.is_none() {
            return Err(missing);
        }

        *saved = Some(bounds);
        Ok(())
    }

    fn row(&self, var: slot::Var) -> Option<slot::Row> {
        u32::try_from(var.slot())
            .ok()?
            .checked_sub(self.structurals)
            .map(slot::Row::from_slot)
    }
}

/// Row-wise PRICE over the nonbasic part of long rows.
///
/// Only rows of at least PRICE_DENSE_ROW entries keep a nonbasic copy, kept in step with every basis change, refill, repair, append and hot-start copy; debug cross-check against the partition.
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
/// - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
pub(crate) mod nonbasic {
    use crate::index::Key as _;
    use crate::state::partition;
    use crate::{counter, policy, session};
    use crate::{slot, sparse};

    // The long rows of the scaled matrix over the nonbasic structurals alone, which PRICE reads
    // instead of every entry of such a row and discarding the basic ones. Only rows of at least
    // `PRICE_DENSE_ROW` entries are kept: a short row costs PRICE little, and keeping it would cost
    // every pivot its entering and leaving columns' entries in it. A kept row holds its nonbasic
    // entries at the front of a block of its full length; an entry leaves by moving the block's last
    // into its slot, so a variable changing sides costs its entries in kept rows. The order within a
    // row changes as entries come and go: PRICE adds each variable's terms in the order of the rows
    // of ρ_r, and the pattern of α_r is tidied after, so that order changes no bit.
    #[derive(Debug)]
    pub(crate) struct Nonbasic {
        mode: ActivityMode,
        rows: Vec<RowBlock>,
        pool: BlockPool,
        entries: Vec<MatrixEntry>,
        columns: ColumnMap,
        upkeep: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ActivityMode {
        Empty,
        Active,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RowKept {
        Skipped,
        Kept,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct RowBlock {
        kept: RowKept,
        start: u32,
        held: u32,
    }

    #[derive(Clone, Debug, Default)]
    struct BlockPool {
        var: Vec<slot::Var>,
        value: Vec<f64>,
        holds: Vec<u32>,
    }

    #[derive(Clone, Copy, Debug)]
    struct MatrixEntry {
        row: slot::Row,
        value: f64,
        slot: u32,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct ColumnMap {
        start: Vec<u32>,
        entries: Vec<u32>,
    }

    impl Nonbasic {
        const ABSENT: u32 = u32::MAX;

        // Every structural nonbasic, as on the slack basis. The matrix's own offsets are in range by
        // construction, so a miss here can only skip an entry, which `agrees` would report.
        pub(crate) fn new(by_row: &sparse::Lines<slot::Var, f64>, structurals: u32) -> Nonbasic {
            let row_count = by_row.count();
            let kept: Vec<RowKept> = (0..row_count)
                .map(|row| {
                    if by_row.length(row).unwrap_or(0) >= policy::PRICE_DENSE_ROW {
                        RowKept::Kept
                    } else {
                        RowKept::Skipped
                    }
                })
                .collect();
            if !kept.contains(&RowKept::Kept) {
                let rows = kept
                    .into_iter()
                    .map(|kept| RowBlock {
                        kept,
                        start: 0,
                        held: 0,
                    })
                    .collect();
                return Nonbasic {
                    mode: ActivityMode::Empty,
                    rows,
                    pool: BlockPool::default(),
                    entries: Vec::new(),
                    columns: ColumnMap::default(),
                    upkeep: 0,
                };
            }
            let mut total = 0_u32;
            let mut rows = Vec::with_capacity(kept.len().saturating_add(1));
            for (row, &row_kept) in (0..row_count).zip(&kept) {
                let length = if row_kept == RowKept::Kept {
                    u32::try_from(by_row.length(row).unwrap_or(0)).unwrap_or(u32::MAX)
                } else {
                    0
                };
                rows.push(RowBlock {
                    kept: row_kept,
                    start: total,
                    held: length,
                });
                total = total.saturating_add(length);
            }
            rows.push(RowBlock {
                kept: RowKept::Skipped,
                start: total,
                held: 0,
            });

            let mut pool_var = Vec::with_capacity(total as usize);
            let mut pool_value = Vec::with_capacity(total as usize);
            let mut pool_holds = Vec::with_capacity(total as usize);
            let mut entries = Vec::with_capacity(total as usize);
            for (row_idx, &row_kept) in (0..row_count).zip(&kept) {
                if row_kept != RowKept::Kept {
                    continue;
                }
                for (var, value) in by_row.line(row_idx).into_iter().flatten() {
                    let entry_idx = u32::try_from(entries.len()).unwrap_or(u32::MAX);
                    pool_var.push(var);
                    pool_value.push(value);
                    pool_holds.push(entry_idx);
                    entries.push(MatrixEntry {
                        row: slot::Row::from_slot(row_idx),
                        value,
                        slot: entry_idx,
                    });
                }
            }

            let mut column_start = vec![0_u32; structurals as usize + 1];
            for var in &pool_var {
                if let Some(count) = column_start.get_mut(var.slot() + 1) {
                    *count += 1;
                }
            }
            let mut running = 0_u32;
            for slot in &mut column_start {
                running += *slot;
                *slot = running;
            }
            let mut cursor = column_start.clone();
            let mut column_entries = vec![0_u32; pool_var.len()];
            for (entry, var) in (0_u32..).zip(&pool_var) {
                let Some(next) = cursor.get_mut(var.slot()) else {
                    continue;
                };
                if let Some(stored) = column_entries.get_mut(*next as usize) {
                    *stored = entry;
                    *next += 1;
                }
            }

            Nonbasic {
                mode: ActivityMode::Active,
                rows,
                pool: BlockPool {
                    var: pool_var,
                    value: pool_value,
                    holds: pool_holds,
                },
                entries,
                columns: ColumnMap {
                    start: column_start,
                    entries: column_entries,
                },
                upkeep: 0,
            }
        }

        pub(crate) fn keeps(&self, row: slot::Row) -> bool {
            self.mode == ActivityMode::Active
                && self
                    .rows
                    .get(row.slot())
                    .is_some_and(|block| block.kept == RowKept::Kept)
        }

        pub(crate) fn row_len(&self, row: slot::Row) -> Option<usize> {
            if self.mode == ActivityMode::Empty {
                return Some(0);
            }
            self.rows.get(row.slot()).map(|block| block.held as usize)
        }

        // The nonbasic entries of a kept row as contiguous slices, in no particular order.
        pub(crate) fn row_slices(&self, row: slot::Row) -> Option<(&[slot::Var], &[f64])> {
            if self.mode == ActivityMode::Empty {
                return None;
            }
            let block = self.rows.get(row.slot())?;
            let begin = block.start as usize;
            let end = begin + block.held as usize;
            let vars = self.pool.var.get(begin..end)?;
            let values = self.pool.value.get(begin..end)?;

            Some((vars, values))
        }

        // Holds exactly the nonbasic structurals of the partition again.
        pub(crate) fn refill(
            &mut self,
            partition: &partition::Partition,
        ) -> Result<(), session::InvariantError> {
            if self.mode == ActivityMode::Empty {
                return Ok(());
            }
            for block in &mut self.rows {
                block.held = 0;
            }
            for entry in &mut self.entries {
                entry.slot = Nonbasic::ABSENT;
            }
            for slot in 0..self.structurals() {
                let var = slot::Var::from_slot(slot);
                if !partition.is_basic(var)? {
                    self.insert(var)?;
                }
            }
            Ok(())
        }

        // The entering variable becomes basic and the leaving one nonbasic; logicals hold no entries.
        pub(crate) fn exchange(
            &mut self,
            entering: slot::Var,
            leaving: slot::Var,
        ) -> Result<(), session::InvariantError> {
            if self.mode == ActivityMode::Empty {
                return Ok(());
            }
            if entering.slot() < self.structurals() as usize {
                self.remove(entering)?;
            }
            if leaving.slot() < self.structurals() as usize {
                self.insert(leaving)?;
            }
            Ok(())
        }

        // Just built and refilled afresh over a model with rows appended at once: the upkeep becomes
        // that of a refill over its leading `rows` rows only, the model the first of them made.
        pub(crate) fn refilled_to(&mut self, rows: usize) {
            if self.mode == ActivityMode::Empty {
                self.upkeep = 0;
                return;
            }
            self.upkeep = self.held_through(rows);
        }

        // Adds the upkeep that refills over the models of each of `models` leading rows would count,
        // from the entries the rows hold now.
        pub(crate) fn refilled_over(&mut self, models: std::ops::Range<usize>) {
            if self.mode == ActivityMode::Empty {
                return;
            }
            let mut model = self.held_through(models.start);
            let mut over: u64 = 0;
            for row in models {
                over = over.saturating_add(model);
                model = model
                    .saturating_add(self.rows.get(row).map_or(0, |block| u64::from(block.held)));
            }
            self.upkeep = self.upkeep.saturating_add(over);
        }

        // The entries the leading `rows` rows hold.
        fn held_through(&self, rows: usize) -> u64 {
            self.rows
                .iter()
                .take(rows)
                .map(|block| u64::from(block.held))
                .sum()
        }

        pub(crate) fn take_upkeep(&mut self) -> u64 {
            std::mem::take(&mut self.upkeep)
        }

        // The entries a copy of the nonbasic activity writes: its row blocks, the pooled kept
        // entries, the matrix entries and the column map, every array `clone_from` copies.
        pub(crate) fn footprint(&self) -> u64 {
            counter::copied([
                self.rows.len(),
                self.pool.var.len(),
                self.pool.value.len(),
                self.pool.holds.len(),
                self.entries.len(),
                self.columns.start.len(),
                self.columns.entries.len(),
            ])
        }

        // Whether a kept row holds exactly the entries of the matrix's row whose variable is
        // nonbasic, and another row none.
        #[cfg(any(test, debug_assertions))]
        pub(crate) fn agrees(
            &self,
            row: slot::Row,
            by_row: &sparse::Lines<slot::Var, f64>,
            partition: &partition::Partition,
        ) -> Result<bool, session::InvariantError> {
            let missing = session::InvariantError {
                at: "nonbasic::agrees",
            };
            let line = u32::try_from(row.slot()).map_err(|_| missing)?;
            let line_entries = by_row.line(line).ok_or(missing)?;
            if !self.keeps(row) {
                return Ok(self.mode == ActivityMode::Empty
                    || self
                        .rows
                        .get(row.slot())
                        .is_some_and(|block| block.held == 0));
            }
            let block = self.rows.get(row.slot()).ok_or(missing)?;
            let begin = block.start;
            let next_row = row.slot().checked_add(1).ok_or(missing)?;
            let end = self.rows.get(next_row).ok_or(missing)?.start;
            let held = block.held;
            let held_end = begin.checked_add(held).ok_or(missing)?;
            if held_end > end {
                return Ok(false);
            }
            let mut count = 0_u32;
            let mut expected_held = 0_u32;

            for (var, value) in line_entries {
                let Some(entry) = begin.checked_add(count).filter(|&entry| entry < end) else {
                    return Ok(false);
                };
                count += 1;
                let slot = self.entries.get(entry as usize).ok_or(missing)?.slot;

                if partition.is_basic(var)? {
                    if slot != Nonbasic::ABSENT {
                        return Ok(false);
                    }
                    continue;
                }
                if slot < begin || slot >= held_end {
                    return Ok(false);
                }
                let slot = slot as usize;
                if self.pool.holds.get(slot) != Some(&entry)
                    || self.pool.var.get(slot) != Some(&var)
                    || self.pool.value.get(slot).map(|v| v.to_bits()) != Some(value.to_bits())
                {
                    return Ok(false);
                }
                expected_held += 1;
            }

            Ok(count == end.saturating_sub(begin) && expected_held == held)
        }

        fn structurals(&self) -> u32 {
            u32::try_from(self.columns.start.len().saturating_sub(1)).unwrap_or(u32::MAX)
        }

        fn insert(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "nonbasic::insert",
            };
            let (begin, end) = Nonbasic::span(&self.columns.start, var).ok_or(missing)?;

            for at in begin..end {
                let entry_idx = *self.columns.entries.get(at).ok_or(missing)?;
                let entry = self.entries.get_mut(entry_idx as usize).ok_or(missing)?;
                let block = self.rows.get_mut(entry.row.slot()).ok_or(missing)?;
                let slot = block.start + block.held;
                block.held += 1;

                if entry.slot != Nonbasic::ABSENT {
                    return Err(missing);
                }
                entry.slot = slot;
                let entry_value = entry.value;
                *self.pool.var.get_mut(slot as usize).ok_or(missing)? = var;
                *self.pool.value.get_mut(slot as usize).ok_or(missing)? = entry_value;
                *self.pool.holds.get_mut(slot as usize).ok_or(missing)? = entry_idx;
            }
            self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
            Ok(())
        }

        fn remove(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "nonbasic::remove",
            };
            let (begin, end) = Nonbasic::span(&self.columns.start, var).ok_or(missing)?;

            for at in begin..end {
                let entry_idx = *self.columns.entries.get(at).ok_or(missing)?;
                let (entry_row, slot) = {
                    let entry = self.entries.get_mut(entry_idx as usize).ok_or(missing)?;
                    (
                        entry.row,
                        std::mem::replace(&mut entry.slot, Nonbasic::ABSENT),
                    )
                };
                let block = self.rows.get_mut(entry_row.slot()).ok_or(missing)?;
                block.held = block.held.checked_sub(1).ok_or(missing)?;
                let last = block.start + block.held;
                if slot == Nonbasic::ABSENT || slot > last {
                    return Err(missing);
                }

                let moved = *self.pool.holds.get(last as usize).ok_or(missing)?;
                let moved_var = *self.pool.var.get(last as usize).ok_or(missing)?;
                let moved_value = *self.pool.value.get(last as usize).ok_or(missing)?;
                *self.pool.holds.get_mut(slot as usize).ok_or(missing)? = moved;
                *self.pool.var.get_mut(slot as usize).ok_or(missing)? = moved_var;
                *self.pool.value.get_mut(slot as usize).ok_or(missing)? = moved_value;
                if moved != entry_idx {
                    self.entries.get_mut(moved as usize).ok_or(missing)?.slot = slot;
                }
            }
            self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
            Ok(())
        }

        // What the slot of a held matrix entry holds: its variable, its value's bits and whether it
        // points back at the entry; None while the entry is absent.
        fn content(&self, entry: usize) -> Option<(Option<slot::Var>, Option<u64>, bool)> {
            let slot = self.entries.get(entry)?.slot;
            if slot == Nonbasic::ABSENT {
                return None;
            }
            let slot = slot as usize;

            Some((
                self.pool.var.get(slot).copied(),
                self.pool.value.get(slot).map(|value| value.to_bits()),
                self.pool.holds.get(slot).map(|&held| held as usize) == Some(entry),
            ))
        }

        fn span(column_start: &[u32], var: slot::Var) -> Option<(usize, usize)> {
            let begin = *column_start.get(var.slot())? as usize;
            let end = *column_start.get(var.slot() + 1)? as usize;

            Some((begin, end))
        }
    }

    // The same rows hold the same entries with the same contents, whatever order the history left
    // them in: per matrix entry, the variable and value its slot holds and whether that slot points
    // back at it, or nothing while it is absent.
    impl PartialEq for Nonbasic {
        fn eq(&self, other: &Nonbasic) -> bool {
            self.mode == other.mode
                && self.rows == other.rows
                && self.entries.len() == other.entries.len()
                && self
                    .entries
                    .iter()
                    .zip(&other.entries)
                    .all(|(a, b)| a.row == b.row && a.value.to_bits() == b.value.to_bits())
                && self.columns == other.columns
                && (0..self.entries.len()).all(|entry| self.content(entry) == other.content(entry))
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers. The upkeep is the
    // engine's own work, drained after every operation, and is not copied.
    impl Clone for Nonbasic {
        fn clone(&self) -> Nonbasic {
            Nonbasic {
                mode: self.mode,
                rows: self.rows.clone(),
                pool: self.pool.clone(),
                entries: self.entries.clone(),
                columns: self.columns.clone(),
                upkeep: 0,
            }
        }

        fn clone_from(&mut self, source: &Nonbasic) {
            self.mode = source.mode;
            self.rows.clone_from(&source.rows);
            self.pool.var.clone_from(&source.pool.var);
            self.pool.value.clone_from(&source.pool.value);
            self.pool.holds.clone_from(&source.pool.holds);
            self.entries.clone_from(&source.entries);
            self.columns.clone_from(&source.columns);
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::index::Key as _;
        use crate::state::domain::nonbasic;
        use crate::state::partition;
        use crate::{slot, sparse};

        struct Rng(u64);

        impl Rng {
            fn below(&mut self, bound: u32) -> u32 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                u32::try_from((z ^ (z >> 31)) % u64::from(bound)).unwrap()
            }
        }

        // Rows of up to `width` entries over `structurals` columns, zeros among them, as PRICE reads
        // every stored entry.
        fn matrix(
            rng: &mut Rng,
            rows: u32,
            structurals: u32,
            width: u32,
        ) -> sparse::Lines<slot::Var, f64> {
            sparse::Lines::from_lines((0..rows).map(|_| {
                let mut columns: Vec<u32> = (0..rng.below(width + 1))
                    .map(|_| rng.below(structurals))
                    .collect();
                columns.sort_unstable();
                columns.dedup();
                columns
                    .into_iter()
                    .map(|column| (slot::Var::from_slot(column), f64::from(rng.below(7)) - 3.0))
                    .collect::<Vec<_>>()
            }))
        }

        fn agrees_everywhere(
            nonbasic: &nonbasic::Nonbasic,
            by_row: &sparse::Lines<slot::Var, f64>,
            partition: &partition::Partition,
        ) -> bool {
            (0..by_row.count()).all(|row| {
                nonbasic
                    .agrees(slot::Row::from_slot(row), by_row, partition)
                    .unwrap()
            })
        }

        // Random pivots between structurals and logicals keep every long row holding exactly its
        // nonbasic entries and every short row none, and a refill from the partition holds the same
        // entries as the history did.
        #[test]
        fn exchanges_keep_the_rows_of_the_nonbasic_structurals() {
            let mut rng = Rng(3);
            for (rows, structurals, width) in [(5, 50, 80), (40, 90, 60), (60, 70, 70)] {
                let by_row = matrix(&mut rng, rows, structurals, width);
                let mut partition = partition::Partition::slack(structurals, rows);
                let mut nb = nonbasic::Nonbasic::new(&by_row, structurals);
                assert!(agrees_everywhere(&nb, &by_row, &partition));

                for _ in 0..400 {
                    let position = slot::Position::from_slot(rng.below(rows));
                    let entering = slot::Var::from_slot(rng.below(structurals + rows));
                    if partition.is_basic(entering).unwrap() {
                        continue;
                    }
                    let leaving = partition
                        .exchange(position, entering, partition::Status::Lower)
                        .unwrap();
                    nb.exchange(entering, leaving).unwrap();
                    assert!(agrees_everywhere(&nb, &by_row, &partition));
                }

                let mut refilled = nonbasic::Nonbasic::new(&by_row, structurals);
                refilled.refill(&partition).unwrap();
                assert!(agrees_everywhere(&refilled, &by_row, &partition));
                assert_eq!(refilled, nb);
                let kept = (0..rows).any(|row| nb.keeps(slot::Row::from_slot(row)));
                assert!(kept, "{rows} rows, none kept");
                assert!(nb.take_upkeep() > 0);
                assert_eq!(nb.take_upkeep(), 0);
            }
        }

        // A variable that is already where an exchange would put it is an invariant error, not a
        // silent duplicate.
        #[test]
        fn exchanging_a_basic_structural_in_again_is_an_invariant_error() {
            let by_row = sparse::Lines::from_lines([(0..40)
                .map(|column| (slot::Var::from_slot(column), 1.0))
                .collect::<Vec<_>>()]);
            let mut nb = nonbasic::Nonbasic::new(&by_row, 40);
            let (column, logical) = (slot::Var::from_slot(0), slot::Var::from_slot(40));

            assert!(nb.keeps(slot::Row::from_slot(0)));
            nb.exchange(column, logical).unwrap();
            assert!(nb.exchange(column, logical).is_err());
        }

        // Equality reads what the slots hold, not only which entries are held: a slot holding the wrong
        // value or variable makes the copy unequal, though the same entries are present.
        #[test]
        fn equality_compares_what_each_slot_holds() {
            let by_row = sparse::Lines::from_lines([(0..40)
                .map(|column| (slot::Var::from_slot(column), f64::from(column) + 1.0))
                .collect::<Vec<_>>()]);
            let nb = nonbasic::Nonbasic::new(&by_row, 40);

            let mut valued = nb.clone();
            *valued.pool.value.first_mut().unwrap() = -1.0;
            assert_ne!(valued, nb);

            let mut named = nb.clone();
            named.pool.var.swap(0, 1);
            named.pool.value.swap(0, 1);
            assert_ne!(named, nb);

            let mut reordered = nb.clone();
            reordered.pool.var.swap(0, 1);
            reordered.pool.value.swap(0, 1);
            reordered.pool.holds.swap(0, 1);
            let s0 = reordered.entries.first().unwrap().slot;
            let s1 = reordered.entries.get(1).unwrap().slot;
            reordered.entries.get_mut(0).unwrap().slot = s1;
            reordered.entries.get_mut(1).unwrap().slot = s0;
            assert_eq!(reordered, nb);
        }
    }
}
