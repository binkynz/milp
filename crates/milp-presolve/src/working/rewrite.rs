//! Checked working-state rewrite transactions for bounds, rows, and substitutions.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_core::domain;
use milp_core::model::{column, row};

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::working;
use crate::working::{objective, row as working_row, substitute};

/// Result of attempting to update one column bound inside [`working::Working`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundUpdate {
    Unchanged,
    Updated,
    Infeasible,
}

impl working::Working {
    /// Tightens one side of `col_slot`'s domain, returning whether the domain narrowed or emptied.
    pub(crate) fn apply_bound(
        &mut self,
        col_slot: u32,
        side: domain::Side,
        value: i64,
        record_entry: Option<record::Record>,
        witness: Option<row::Id>,
    ) -> BoundUpdate {
        let Ok(idx) = usize::try_from(col_slot) else {
            return BoundUpdate::Unchanged;
        };
        let (Some(&cur), Some(&open)) = (self.columns.boxes.get(idx), self.columns.opens.get(idx))
        else {
            return BoundUpdate::Unchanged;
        };
        let mut lo = cur.lower();
        let mut hi = cur.upper();
        let mut lo_open = open.is_lower_open();
        let mut hi_open = open.is_upper_open();
        let mut narrowed = false;
        match side {
            domain::Side::Lower => {
                if value > domain::Bounds::LIMIT {
                    self.record_contradiction(outcome::Contradiction::Column {
                        column: column::Id::new(col_slot),
                        row: witness.unwrap_or_else(|| row::Id::new(0)),
                    });
                    return BoundUpdate::Infeasible;
                }
                if lo_open || value > lo {
                    lo = if lo_open { value } else { lo.max(value) };
                    lo_open = false;
                    narrowed = true;
                }
            }
            domain::Side::Upper => {
                if value < -domain::Bounds::LIMIT {
                    self.record_contradiction(outcome::Contradiction::Column {
                        column: column::Id::new(col_slot),
                        row: witness.unwrap_or_else(|| row::Id::new(0)),
                    });
                    return BoundUpdate::Infeasible;
                }
                if hi_open || value < hi {
                    hi = if hi_open { value } else { hi.min(value) };
                    hi_open = false;
                    narrowed = true;
                }
            }
        }
        if !narrowed {
            return BoundUpdate::Unchanged;
        }
        if lo > hi {
            self.record_contradiction(outcome::Contradiction::Column {
                column: column::Id::new(col_slot),
                row: witness.unwrap_or_else(|| row::Id::new(0)),
            });
            return BoundUpdate::Infeasible;
        }
        let Ok(next_bounds) = domain::Bounds::new(lo, hi) else {
            self.record_contradiction(outcome::Contradiction::Column {
                column: column::Id::new(col_slot),
                row: witness.unwrap_or_else(|| row::Id::new(0)),
            });
            return BoundUpdate::Infeasible;
        };
        if let Some(slot) = self.columns.boxes.get_mut(idx) {
            *slot = next_bounds;
        }
        if let Some(slot) = self.columns.opens.get_mut(idx) {
            *slot = working_row::Open::new(
                working_row::SideFreedom::from_open(lo_open),
                working_row::SideFreedom::from_open(hi_open),
            );
        }
        if let Some(entry) = record_entry {
            self.journal.log.records.push(entry);
        }
        if next_bounds.is_fixed()
            && self
                .journal
                .merges
                .fixed_reasons
                .get(idx)
                .is_some_and(Option::is_none)
            && let Some(reason_slot) = self.journal.merges.fixed_reasons.get_mut(idx)
        {
            *reason_slot = Some(record::Fixing::Forced);
        }
        self.mark_column_dirty(col_slot);

        BoundUpdate::Updated
    }

    /// Fixes `col_slot` to `value`, recording the given [`record::Fixing`] reason.
    pub(crate) fn fix_column(
        &mut self,
        col_slot: u32,
        value: i64,
        fixing: record::Fixing,
        witness: Option<row::Id>,
    ) -> BoundUpdate {
        let Ok(idx) = usize::try_from(col_slot) else {
            return BoundUpdate::Unchanged;
        };
        let (Some(&cur), Some(&open)) = (self.columns.boxes.get(idx), self.columns.opens.get(idx))
        else {
            return BoundUpdate::Unchanged;
        };
        if !open.is_lower_open() && value < cur.lower()
            || !open.is_upper_open() && value > cur.upper()
        {
            self.record_contradiction(outcome::Contradiction::Column {
                column: column::Id::new(col_slot),
                row: witness.unwrap_or_else(|| row::Id::new(0)),
            });
            return BoundUpdate::Infeasible;
        }
        let Ok(fixed) = domain::Bounds::fixed(value) else {
            return BoundUpdate::Infeasible;
        };
        let already_recorded = cur == fixed
            && open.both_bounded()
            && self
                .journal
                .merges
                .fixed_reasons
                .get(idx)
                .is_some_and(Option::is_some);
        if already_recorded {
            return BoundUpdate::Unchanged;
        }
        if let Some(slot) = self.columns.boxes.get_mut(idx) {
            *slot = fixed;
        }
        if let Some(slot) = self.columns.opens.get_mut(idx) {
            *slot = working_row::Open::new(
                working_row::SideFreedom::Bounded,
                working_row::SideFreedom::Bounded,
            );
        }
        if let Some(slot) = self.journal.merges.fixed_reasons.get_mut(idx) {
            *slot = Some(fixing);
        }
        self.journal.log.records.push(record::Record::Fixed {
            column: column::Id::new(col_slot),
            value,
            fixing,
        });
        self.mark_column_dirty(col_slot);

        BoundUpdate::Updated
    }

    pub(crate) fn remove_row(&mut self, row_id: row::Id, record_entry: record::Record) -> bool {
        let Some(cur) = self.matrix.rows.get(row_id.slot()) else {
            return false;
        };
        if cur.liveness() != working_row::Liveness::Live
            || cur.guard() == working_row::Guard::Protected
        {
            return false;
        }
        let cols: Vec<u32> = cur.terms().iter().map(|&(c, _)| c).collect();
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }
        for col_slot in cols {
            if let Ok(c_idx) = usize::try_from(col_slot)
                && let Some(entries) = self.matrix.by_column.get_mut(c_idx)
                && let Ok(pos) = entries.binary_search_by_key(&row_id.get(), |&(r, _)| r)
            {
                entries.remove(pos);
            }
            self.journal.dirty.push_col(col_slot);
        }
        if let Some(listed) = self.matrix.rows.get_mut(row_id.slot()) {
            listed.remove();
        }
        self.journal.log.records.push(record_entry);
        self.charge(1);

        true
    }

    pub(crate) fn drop_row_side(
        &mut self,
        row_id: row::Id,
        side: domain::Side,
        record_entry: record::Record,
    ) -> bool {
        let Some(listed) = self.matrix.rows.get_mut(row_id.slot()) else {
            return false;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() == working_row::Guard::Protected
        {
            return false;
        }
        let next = match side {
            domain::Side::Lower => {
                if listed.lower().is_none() || listed.upper().is_none() {
                    return false;
                }
                (None, listed.upper())
            }
            domain::Side::Upper => {
                if listed.lower().is_none() || listed.upper().is_none() {
                    return false;
                }
                (listed.lower(), None)
            }
        };
        listed.set_sides(next.0, next.1);
        self.journal.log.records.push(record_entry);
        self.journal.dirty.push_row(row_id.get());
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }

        true
    }

    pub(crate) fn rewrite_row(
        &mut self,
        row_id: row::Id,
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
    ) {
        let old_cols: Vec<u32> = self
            .matrix
            .rows
            .get(row_id.slot())
            .map(|listed| listed.terms().iter().map(|&(col, _)| col).collect())
            .unwrap_or_default();
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }
        let mut sorted_new: Vec<u32> = terms.iter().map(|&(col, _)| col).collect();
        sorted_new.sort_unstable();
        let mut work = u64::try_from(old_cols.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
        for col_slot in old_cols {
            if sorted_new.binary_search(&col_slot).is_ok() {
                continue;
            }
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entries) = self.matrix.by_column.get_mut(idx)
                && let Ok(pos) = entries.binary_search_by_key(&row_id.get(), |&(r, _)| r)
            {
                work = work.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
                entries.remove(pos);
            }
            self.journal.dirty.push_col(col_slot);
        }
        for &(col_slot, a) in &terms {
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entries) = self.matrix.by_column.get_mut(idx)
            {
                match entries.binary_search_by_key(&row_id.get(), |&(r, _)| r) {
                    Ok(pos) => {
                        if let Some(entry) = entries.get_mut(pos) {
                            entry.1 = a;
                        }
                    }
                    Err(pos) => {
                        work =
                            work.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
                        entries.insert(pos, (row_id.get(), a));
                    }
                }
            }
        }
        self.charge(work);
        if let Some(listed) = self.matrix.rows.get_mut(row_id.slot()) {
            listed.rewrite_sides(terms, lower, upper);
        }
        self.journal.dirty.push_row(row_id.get());
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }
    }

    pub(crate) fn upgrade_implied_integer(&mut self, col_id: column::Id, row_id: row::Id) -> bool {
        let Some(kind) = self.columns.kinds.get_mut(col_id.slot()) else {
            return false;
        };
        if *kind == column::Integrality::Integer {
            return false;
        }
        *kind = column::Integrality::Integer;
        if let Some(meta) = self.columns.meta.get_mut(col_id.slot()) {
            meta.implied_integral = super::ImpliedStatus::Implied;
        }
        self.journal
            .log
            .records
            .push(record::Record::ImpliedInteger {
                column: col_id,
                row: row_id,
            });
        self.mark_column_dirty(col_id.get());

        true
    }

    pub(crate) fn commit_substitution(
        &mut self,
        column: column::Id,
        defining_row: Option<row::Id>,
        formula: substitute::Formula,
        journal_record: record::Record,
        max_live_degree: usize,
        max_fill: i64,
    ) -> bool {
        if self.guards.protected.column(column.slot()) != protected::Guard::Open
            || self.is_eliminated(column.get())
        {
            return false;
        }
        if let Some(def) = defining_row
            && self.matrix.rows.get(def.slot()).is_none_or(|r| {
                r.liveness() != working_row::Liveness::Live || r.guard() != working_row::Guard::Open
            })
        {
            return false;
        }
        let sub_idx = self.matrix.substitutions.len();
        let inc: Vec<u32> = self
            .matrix
            .by_column
            .get(column.slot())
            .map(|list| list.iter().map(|&(r, _)| r).collect())
            .unwrap_or_default();
        let mut live_degree = 0_usize;
        let mut net_fill = 0_i64;
        let mut row_updates = Vec::new();
        for other_slot in inc {
            let Ok(r_idx) = usize::try_from(other_slot) else {
                continue;
            };
            let Some(other) = self.matrix.rows.get(r_idx) else {
                continue;
            };
            if other.liveness() != working_row::Liveness::Live {
                continue;
            }
            live_degree = live_degree.saturating_add(1);
            if live_degree > max_live_degree {
                return false;
            }
            if defining_row.is_some_and(|def| def.get() == other_slot) {
                continue;
            }
            if other.guard() != working_row::Guard::Open {
                return false;
            }
            let read = other.entries();
            let rewritten = substitute::SubMath::substitute_into_row(
                other.terms(),
                other.lower(),
                other.upper(),
                &self.columns.boxes,
                &self.columns.opens,
                &formula,
                substitute::Limits::Enforced,
            );
            self.charge(read);
            let Some(rewritten) = rewritten else {
                return false;
            };
            let Some(next_fill) = net_fill.checked_add(rewritten.net_fill) else {
                return false;
            };
            net_fill = next_fill;
            row_updates.push((row::Id::new(other_slot), rewritten));
        }
        if net_fill > max_fill {
            return false;
        }
        let mut obj_updates: Vec<(usize, objective::ObjectivePatch)> = Vec::new();
        let mut obj_read = 0_u64;
        let formula_charge =
            1_u64.saturating_add(u64::try_from(formula.terms.len()).unwrap_or(u64::MAX));
        for (obj_idx, obj) in self.matrix.objectives.iter().enumerate() {
            let obj_len = u64::try_from(obj.len()).unwrap_or(u64::MAX);
            let log_cost = u64::from(obj_len.max(1).ilog2()).saturating_add(1);
            obj_read = obj_read.saturating_add(log_cost);
            if !obj.contains(column.get()) {
                continue;
            }
            if obj.guard() == objective::ObjectiveGuard::Pinned {
                self.charge(obj_read);
                return false;
            }
            let level_indices = self
                .guards
                .objective_levels
                .get(obj_idx)
                .map_or(&[][..], Vec::as_slice);
            obj_read = obj_read.saturating_add(log_cost.saturating_mul(formula_charge));
            let Some(patch) = obj.prepare_patch(
                &self.columns.boxes,
                &self.columns.opens,
                &formula,
                level_indices,
                &self.guards.level_offsets,
            ) else {
                self.charge(obj_read);
                return false;
            };
            obj_updates.push((obj_idx, patch));
        }
        self.charge(obj_read);

        for (other_id, rewritten) in row_updates {
            self.rewrite_row(other_id, rewritten.terms, rewritten.lower, rewritten.upper);
            self.journal.dirty.push_rewritten(other_id.get());
        }
        let mut obj_write = 0_u64;
        for (obj_idx, patch) in obj_updates {
            for &(lvl_idx, delta) in &patch.level_deltas {
                if let Some(off) = self.guards.level_offsets.get_mut(lvl_idx) {
                    *off = off.saturating_add(delta);
                }
            }
            let touched = if let Some(obj) = self.matrix.objectives.get_mut(obj_idx) {
                obj.apply_patch(patch)
            } else {
                Vec::new()
            };
            obj_write = obj_write.saturating_add(u64::try_from(touched.len()).unwrap_or(u64::MAX));
            for col_slot in touched {
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(entry) = self.columns.costs.get_mut(idx)
                {
                    *entry = objective::Cost::Named;
                }
            }
        }
        self.charge(obj_write);
        if let Some(row_id) = defining_row {
            self.remove_row(row_id, journal_record);
        } else {
            self.journal.log.records.push(journal_record);
        }
        let sub_terms: Vec<(column::Id, i64)> = formula
            .terms
            .iter()
            .map(|&(slot, coeff)| (column::Id::new(slot), coeff))
            .collect();
        self.matrix
            .substitutions
            .push(map::Substitution::new(column, formula.rhs, sub_terms));
        if let Some(meta) = self.columns.meta.get_mut(column.slot()) {
            meta.substituted = Some(sub_idx);
        }
        self.mark_column_dirty(column.get());

        true
    }

    /// Consumes pending `rewritten` row slots from substitutions, ensuring each row and its
    /// constituent columns are queued in `dirty_rows` / `dirty_cols` for incremental fixpoint passes.
    pub(crate) fn consume_rewritten(&mut self) {
        if self.journal.dirty.rewritten.is_empty() {
            return;
        }
        let rewritten = std::mem::take(&mut self.journal.dirty.rewritten);
        for row_slot in rewritten {
            self.journal.dirty.push_row(row_slot);
            if let Ok(r_idx) = usize::try_from(row_slot)
                && let Some(listed) = self.matrix.rows.get(r_idx)
                && listed.liveness() == working_row::Liveness::Live
            {
                let cols: Vec<u32> = listed.terms().iter().map(|&(col, _)| col).collect();
                for col_slot in cols {
                    self.journal.dirty.push_col(col_slot);
                }
            }
        }
    }
}
