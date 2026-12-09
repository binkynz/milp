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

/// Classification of a derived exact `i128` bound against current bounds and representability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckedBound {
    Skip,
    Apply(i64),
    Infeasible,
}

/// Checks an exact `i128` derived bound on `side` against `(cur, open)` before representability
/// filtering, separating true feasibility contradictions against a finite opposite side from
/// `> 2^53` representability limits on `Free`-sided columns.
pub(crate) fn check_side_bound(
    cur: domain::Bounds,
    open: working_row::Open,
    side: domain::Side,
    value: i128,
) -> CheckedBound {
    match side {
        domain::Side::Lower => {
            if !open.is_upper_open() && value > i128::from(cur.upper()) {
                return CheckedBound::Infeasible;
            }
            if !domain::Bounds::admits(value) {
                return CheckedBound::Skip;
            }
            let Ok(v) = i64::try_from(value) else {
                return CheckedBound::Skip;
            };
            if open.is_lower_open() || v > cur.lower() {
                CheckedBound::Apply(v)
            } else {
                CheckedBound::Skip
            }
        }
        domain::Side::Upper => {
            if !open.is_lower_open() && value < i128::from(cur.lower()) {
                return CheckedBound::Infeasible;
            }
            if !domain::Bounds::admits(value) {
                return CheckedBound::Skip;
            }
            let Ok(v) = i64::try_from(value) else {
                return CheckedBound::Skip;
            };
            if open.is_upper_open() || v < cur.upper() {
                CheckedBound::Apply(v)
            } else {
                CheckedBound::Skip
            }
        }
    }
}

/// Applies a representable bound tightening `value` (`|value| <= domain::Bounds::LIMIT`) onto
/// `(cur, open)`, expanding any `Free` opposite steering endpoint so the internal box stays valid.
pub(crate) fn narrow_box(
    cur: domain::Bounds,
    open: working_row::Open,
    side: domain::Side,
    value: i64,
) -> Option<(domain::Bounds, working_row::Open)> {
    let mut lo = cur.lower();
    let mut hi = cur.upper();
    let mut lo_open = open.is_lower_open();
    let mut hi_open = open.is_upper_open();
    match side {
        domain::Side::Lower => {
            if !lo_open && value <= lo {
                return None;
            }
            lo = value;
            lo_open = false;
            if hi_open && lo > hi {
                hi = domain::Bounds::LIMIT;
            }
        }
        domain::Side::Upper => {
            if !hi_open && value >= hi {
                return None;
            }
            hi = value;
            hi_open = false;
            if lo_open && lo > hi {
                lo = -domain::Bounds::LIMIT;
            }
        }
    }
    let next_bounds = domain::Bounds::new(lo, hi).ok()?;
    let next_open = working_row::Open::new(
        working_row::SideFreedom::from_open(lo_open),
        working_row::SideFreedom::from_open(hi_open),
    );

    Some((next_bounds, next_open))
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
        let v = match check_side_bound(cur, open, side, i128::from(value)) {
            CheckedBound::Infeasible => {
                self.record_contradiction(outcome::Contradiction::Column {
                    column: column::Id::new(col_slot),
                    row: witness.unwrap_or_else(|| row::Id::new(0)),
                });
                return BoundUpdate::Infeasible;
            }
            CheckedBound::Skip => return BoundUpdate::Unchanged,
            CheckedBound::Apply(v) => v,
        };
        let Some((next_bounds, next_open)) = narrow_box(cur, open, side, v) else {
            return BoundUpdate::Unchanged;
        };
        if let Some(slot) = self.columns.boxes.get_mut(idx) {
            *slot = next_bounds;
        }
        if let Some(slot) = self.columns.opens.get_mut(idx) {
            *slot = next_open;
        }
        if let Some(entry) = record_entry {
            self.journal.log.records.push(entry);
        }
        if next_bounds.is_fixed() {
            if !(open.both_bounded() && cur.is_fixed()) {
                self.journal.dirty.push_fixed_for_obj(col_slot);
            }
            if self
                .journal
                .merges
                .fixed_reasons
                .get(idx)
                .is_some_and(Option::is_none)
                && let Some(reason_slot) = self.journal.merges.fixed_reasons.get_mut(idx)
            {
                *reason_slot = Some(record::Fixing::Forced);
            }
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
        if !(open.both_bounded() && cur.is_fixed()) {
            self.journal.dirty.push_fixed_for_obj(col_slot);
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
        self.retire_indicators_for_row(row_id.get());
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
        self.sync_indicators_for_row(row_id.get());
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
        self.sync_indicators_for_row(row_id.get());
        self.journal.dirty.push_row(row_id.get());
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }
    }

    pub(crate) fn remove_col_from_row_keep_sides(&mut self, row_id: row::Id, col_slot: u32) {
        let Some(old_len) = self
            .matrix
            .rows
            .get(row_id.slot())
            .map(|listed| listed.terms().len())
        else {
            return;
        };
        if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
            && self.row_has_binary_term(row_id.get())
        {
            self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
        }
        let removed_from_row = self
            .matrix
            .rows
            .get_mut(row_id.slot())
            .is_some_and(|listed| listed.remove_term_col(col_slot));
        let new_len = self
            .matrix
            .rows
            .get(row_id.slot())
            .map_or(0, |listed| listed.terms().len());
        let mut work = u64::try_from(old_len)
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(new_len).unwrap_or(u64::MAX));
        if let Ok(idx) = usize::try_from(col_slot)
            && let Some(entries) = self.matrix.by_column.get_mut(idx)
            && let Ok(pos) = entries.binary_search_by_key(&row_id.get(), |&(r, _)| r)
        {
            work = work.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
            entries.remove(pos);
        }
        self.charge(work);
        if removed_from_row {
            self.journal.dirty.push_col(col_slot);
            self.sync_indicators_for_row(row_id.get());
            self.journal.dirty.push_row(row_id.get());
            if self.journal.dirty.binary_dirty == working::BinaryDirty::Clean
                && self.row_has_binary_term(row_id.get())
            {
                self.journal.dirty.binary_dirty = working::BinaryDirty::Dirty;
            }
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
            || self.is_merged_head(column.get())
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
                self.journal.dirty.fixed_for_obj(),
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
        let mut touched_cols: Vec<u32> = Vec::new();
        for (obj_idx, patch) in obj_updates {
            for &(lvl_idx, delta) in &patch.level_deltas {
                if let Some(off) = self.guards.level_offsets.get_mut(lvl_idx) {
                    *off = off.saturating_add(delta);
                }
            }
            obj_write = obj_write.saturating_add(patch.work_count);
            let touched = if let Some(obj) = self.matrix.objectives.get_mut(obj_idx) {
                obj.apply_patch(patch)
            } else {
                Vec::new()
            };
            touched_cols.extend(touched);
        }
        touched_cols.sort_unstable();
        touched_cols.dedup();
        for col_slot in touched_cols {
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entry) = self.columns.costs.get_mut(idx)
            {
                *entry = objective::column_profile(col_slot, &self.matrix.objectives);
            }
        }
        self.charge(obj_write);
        if let Some(row_id) = defining_row {
            self.remove_row(row_id, journal_record);
        } else {
            self.journal.log.records.push(journal_record);
        }
        let sub_terms = self.expand_formula_terms(&formula.terms);
        self.matrix.substitutions.push(map::Substitution::new(
            column,
            formula.denom,
            formula.rhs,
            sub_terms,
        ));
        if let Some(meta) = self.columns.meta.get_mut(column.slot()) {
            meta.substituted = Some(sub_idx);
        }
        self.retire_indicators_for_column(column.get());
        self.mark_column_dirty(column.get());

        true
    }

    pub(crate) fn expand_formula_terms(&self, terms: &[(u32, i64)]) -> Vec<(column::Id, i64)> {
        let mut sub_terms: Vec<(column::Id, i64)> = Vec::with_capacity(terms.len());
        for &(slot, coeff) in terms {
            if self.is_merged_head(slot)
                && let Some(run) = self.journal.merges.runs.iter().find(|r| r.head == slot)
            {
                for member in &run.members {
                    sub_terms.push((member.column, coeff));
                }
            } else {
                sub_terms.push((column::Id::new(slot), coeff));
            }
        }
        sub_terms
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

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column};

    use crate::primal;
    use crate::working;
    use crate::working::{rewrite, row as working_row};

    #[test]
    fn free_sided_wide_bounds_never_trigger_false_infeasibility() {
        let mut pb = builder::Builder::new();
        let x_free_both = pb
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x_free_up = pb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let x_free_lo = pb
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(10),
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let mip = pb.build();
        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());

        // Tightening past `Bounds::LIMIT` on a `Free` opposite side must skip cleanly, never Infeasible.
        assert_eq!(
            work.apply_bound(
                x_free_up.get(),
                domain::Side::Lower,
                domain::Bounds::LIMIT + 1,
                None,
                None,
            ),
            rewrite::BoundUpdate::Unchanged
        );
        assert_eq!(
            work.apply_bound(
                x_free_lo.get(),
                domain::Side::Upper,
                -domain::Bounds::LIMIT - 1,
                None,
                None,
            ),
            rewrite::BoundUpdate::Unchanged
        );
        assert!(work.journal.log.contradiction.is_none());

        // Simulate tight steering bounds [-1024, 1024] on `x_free_both` while both ends stay `Free`.
        *work.columns.boxes.get_mut(x_free_both.slot()).unwrap() =
            domain::Bounds::new(-1024, 1024).unwrap();
        *work.columns.opens.get_mut(x_free_both.slot()).unwrap() = working_row::Open::new(
            working_row::SideFreedom::Free,
            working_row::SideFreedom::Free,
        );
        assert_eq!(
            work.apply_bound(x_free_both.get(), domain::Side::Lower, 5_000, None, None),
            rewrite::BoundUpdate::Updated
        );
        assert_eq!(
            work.columns
                .boxes
                .get(x_free_both.slot())
                .map(|b| b.lower()),
            Some(5_000)
        );
        assert!(
            work.columns
                .opens
                .get(x_free_both.slot())
                .is_some_and(|o| o.is_upper_open())
        );
        assert!(
            work.columns
                .opens
                .get(x_free_both.slot())
                .is_some_and(|o| !o.is_lower_open())
        );
    }

    #[test]
    fn check_side_bound_checks_exact_i128_contradiction_before_i64_skip() {
        let bounded = domain::Bounds::new(0, 10).unwrap();
        let bounded_open = working_row::Open::new(
            working_row::SideFreedom::Bounded,
            working_row::SideFreedom::Bounded,
        );
        let free_up_open = working_row::Open::new(
            working_row::SideFreedom::Bounded,
            working_row::SideFreedom::Free,
        );
        let free_lo_open = working_row::Open::new(
            working_row::SideFreedom::Free,
            working_row::SideFreedom::Bounded,
        );

        let above_i64 = i128::from(i64::MAX) + 7;
        let below_i64 = i128::from(i64::MIN) - 7;
        assert_eq!(
            rewrite::check_side_bound(bounded, bounded_open, domain::Side::Lower, above_i64),
            rewrite::CheckedBound::Infeasible
        );
        assert_eq!(
            rewrite::check_side_bound(bounded, bounded_open, domain::Side::Upper, below_i64),
            rewrite::CheckedBound::Infeasible
        );
        assert_eq!(
            rewrite::check_side_bound(bounded, free_up_open, domain::Side::Lower, above_i64),
            rewrite::CheckedBound::Skip
        );
        assert_eq!(
            rewrite::check_side_bound(bounded, free_lo_open, domain::Side::Upper, below_i64),
            rewrite::CheckedBound::Skip
        );
    }
}
