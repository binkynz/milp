//! Sparse `i128` row min/max activity maintenance and deterministic domain
//! propagation over linear rows, native indicators, cardinalities, cliques,
//! and binary implications.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::node as space_node;

use crate::kernel::{model, structure, trail};

/// Exact `i128` minimum/maximum row activity accumulator paired with free-term counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowActivity {
    /// Sum of finite minimum-activity term contributions.
    pub min_finite: i128,
    /// Sum of finite maximum-activity term contributions.
    pub max_finite: i128,
    /// Number of terms contributing `-infinity` to minimum activity.
    pub free_min: u32,
    /// Number of terms contributing `+infinity` to maximum activity.
    pub free_max: u32,
    /// Number of terms whose `i128` product or sum overflowed.
    pub overflow_terms: u32,
}

impl RowActivity {
    /// Computes exact min/max activity over `terms` and active `boxes`.
    #[must_use]
    pub fn compute(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Self {
        let mut act = Self::default();
        for term in terms {
            let Some(&cbox) = boxes.get(term.column.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(term.coeff, cbox);
        }

        act
    }

    fn term_ends(coeff: i64, cbox: trail::ColBox) -> (Option<i128>, Option<i128>) {
        if coeff == 0 {
            return (Some(0), Some(0));
        }
        let a = i128::from(coeff);
        let mul = |ep: domain::Endpoint| ep.finite().and_then(|v| a.checked_mul(i128::from(v)));
        if coeff > 0 {
            (mul(cbox.lower), mul(cbox.upper))
        } else {
            (mul(cbox.upper), mul(cbox.lower))
        }
    }

    fn add_term(&mut self, coeff: i64, cbox: trail::ColBox) {
        let (lo, hi) = Self::term_ends(coeff, cbox);
        match lo {
            Some(v) => match self.min_finite.checked_add(v) {
                Some(sum) => self.min_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_min = self.free_min.saturating_add(1),
        }
        match hi {
            Some(v) => match self.max_finite.checked_add(v) {
                Some(sum) => self.max_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_max = self.free_max.saturating_add(1),
        }
    }

    /// Incrementally updates activity in `O(1)` when a column interval changes,
    /// returning `false` if a full recomputation is needed (e.g. overflow recovery).
    fn try_adjust_term(
        &mut self,
        coeff: i64,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
    ) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (old_lo, old_hi) = Self::term_ends(coeff, old_box);
        let (new_lo, new_hi) = Self::term_ends(coeff, new_box);

        match (old_lo, new_lo) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .min_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, Some(nv)) => {
                self.free_min = self.free_min.saturating_sub(1);
                let Some(next) = self.min_finite.checked_add(nv) else {
                    return false;
                };
                self.min_finite = next;
            }
            (Some(ov), None) => {
                self.free_min = self.free_min.saturating_add(1);
                let Some(next) = self.min_finite.checked_sub(ov) else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, None) => {}
        }

        match (old_hi, new_hi) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .max_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, Some(nv)) => {
                self.free_max = self.free_max.saturating_sub(1);
                let Some(next) = self.max_finite.checked_add(nv) else {
                    return false;
                };
                self.max_finite = next;
            }
            (Some(ov), None) => {
                self.free_max = self.free_max.saturating_add(1);
                let Some(next) = self.max_finite.checked_sub(ov) else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, None) => {}
        }

        true
    }

    fn is_infeasible(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && self.free_max == 0
            && self.max_finite < i128::from(min_req)
        {
            return true;
        }
        if let Some(max_req) = hi
            && self.free_min == 0
            && self.min_finite > i128::from(max_req)
        {
            return true;
        }

        false
    }

    fn always_satisfied(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && (self.free_min > 0 || self.min_finite < i128::from(min_req))
        {
            return false;
        }
        if let Some(max_req) = hi
            && (self.free_max > 0 || self.max_finite > i128::from(max_req))
        {
            return false;
        }

        true
    }

    fn residual_min(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (t_min, _) = Self::term_ends(term_coeff, cbox);
        match (self.free_min, t_min) {
            (0, Some(v)) => self.min_finite.checked_sub(v),
            (1, None) => Some(self.min_finite),
            _ => None,
        }
    }

    fn residual_max(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (_, t_max) = Self::term_ends(term_coeff, cbox);
        match (self.free_max, t_max) {
            (0, Some(v)) => self.max_finite.checked_sub(v),
            (1, None) => Some(self.max_finite),
            _ => None,
        }
    }
}

/// Residual count summary for a native binary cardinality constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardActivity {
    /// Count of member variables fixed to `1`.
    pub fixed_ones: u32,
    /// Count of member variables that can still take `1` (`upper >= 1`).
    pub max_possible_ones: u32,
}

impl CardActivity {
    fn compute(cols: &[column::Id], boxes: &[trail::ColBox]) -> Self {
        let mut fixed_ones = 0_u32;
        let mut max_possible_ones = 0_u32;
        for &col in cols {
            if let Some(&cbox) = boxes.get(col.slot()) {
                if Self::is_one(cbox) {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
                if Self::can_be_one(cbox) {
                    max_possible_ones = max_possible_ones.saturating_add(1);
                }
            }
        }

        Self {
            fixed_ones,
            max_possible_ones,
        }
    }

    fn is_one(cbox: trail::ColBox) -> bool {
        matches!(cbox.lower, domain::Endpoint::Finite(v) if v >= 1)
    }

    fn can_be_one(cbox: trail::ColBox) -> bool {
        !matches!(cbox.upper, domain::Endpoint::Finite(v) if v <= 0)
    }
}

/// Outcome of running deterministic constraint propagation on [`trail::Trail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropagateOutcome {
    /// All active linear, indicator, cardinality, clique, and implication
    /// constraints reached a consistent fixpoint.
    Consistent {
        /// Number of bound tightenings added to the trail.
        applied: usize,
    },
    /// Domain contradiction detected by `constraint`.
    Conflict {
        /// Constraint identifier witnessing emptiness, if directly attributable.
        constraint: Option<constraint::Id>,
    },
    /// Propagation stopped cleanly upon reaching the active [`clock::DetClock`] frame limit.
    BudgetExpired {
        /// Number of bound tightenings applied before yielding.
        applied: usize,
    },
}

/// Incremental sparse `i128` activity and residual propagator.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Propagation {
    model: Arc<model::Model>,
    boxes_cache: Vec<trail::ColBox>,
    synced_trail_len: usize,
    undo_log: Vec<(column::Id, trail::ColBox)>,
    linear_act: Vec<RowActivity>,
    linear_max_spreads: Vec<Option<i128>>,
    ind_act: Vec<RowActivity>,
    card_act: Vec<CardActivity>,
    linear_queue: BTreeSet<usize>,
    ind_queue: BTreeSet<usize>,
    card_queue: BTreeSet<usize>,
    col_struct_queue: BTreeSet<column::Id>,
}

impl Propagation {
    /// Builds a propagator over `model`, precomputing initial CSR row activities
    /// and queueing all rows for an initial root sweep.
    #[must_use]
    pub fn new(model: Arc<model::Model>) -> Self {
        let mut prop = Self::new_idle(model);
        prop.linear_queue = (0..prop.model.num_linear()).collect();
        prop.ind_queue = (0..prop.model.num_indicators()).collect();
        prop.card_queue = (0..prop.model.num_cardinalities()).collect();
        prop.col_struct_queue = prop.model.columns().iter().map(|c| c.id).collect();
        prop
    }

    /// Builds an incremental propagator over `model` with precomputed CSR row activities
    /// and empty dirty queues for worker-local incremental node propagation below root.
    #[must_use]
    pub fn new_idle(model: Arc<model::Model>) -> Self {
        let boxes_cache = model
            .columns()
            .iter()
            .copied()
            .map(trail::ColBox::from_spec)
            .collect::<Vec<_>>();
        let linear_act = (0..model.num_linear())
            .map(|slot| RowActivity::compute(model.linear_terms(slot), &boxes_cache))
            .collect::<Vec<_>>();
        let linear_max_spreads = (0..model.num_linear())
            .map(|slot| compute_row_max_spread(model.linear_terms(slot), &boxes_cache))
            .collect::<Vec<_>>();
        let ind_act = (0..model.num_indicators())
            .map(|slot| RowActivity::compute(model.indicator_terms(slot), &boxes_cache))
            .collect::<Vec<_>>();
        let card_act = (0..model.num_cardinalities())
            .map(|slot| CardActivity::compute(model.cardinality_columns(slot), &boxes_cache))
            .collect::<Vec<_>>();

        Self {
            model,
            boxes_cache,
            synced_trail_len: 0,
            undo_log: Vec::new(),
            linear_act,
            linear_max_spreads,
            ind_act,
            card_act,
            linear_queue: BTreeSet::new(),
            ind_queue: BTreeSet::new(),
            card_queue: BTreeSet::new(),
            col_struct_queue: BTreeSet::new(),
        }
    }

    /// Captures a rollback marker for the cached box and row-activity undo log.
    #[must_use]
    pub fn mark(&self) -> usize {
        self.undo_log.len()
    }

    /// Returns the trail entry cursor synchronized into cached boxes and activities.
    #[must_use]
    pub const fn synced_trail_len(&self) -> usize {
        self.synced_trail_len
    }

    /// Returns `true` when any row, indicator, cardinality, or structure queue retains work.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        !self.linear_queue.is_empty()
            || !self.ind_queue.is_empty()
            || !self.card_queue.is_empty()
            || !self.col_struct_queue.is_empty()
    }

    /// Synchronizes cached boxes and activities from fixed `trail` bounds without queueing rows
    /// or retaining undo entries.
    pub fn sync_root_boxes_idle(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        for slot in 0..self.model.columns().len() {
            if let (Some(spec), Some(&new_box)) =
                (self.model.columns().get(slot).copied(), target.get(slot))
            {
                self.restore_col_box_without_enqueue(spec.id, new_box);
            }
        }
        self.undo_log.clear();
        self.linear_queue.clear();
        self.ind_queue.clear();
        self.card_queue.clear();
        self.col_struct_queue.clear();
        self.synced_trail_len = trail.len();
    }

    /// Rolls cached column boxes and incremental row activities back to `mark` without
    /// queueing loosened rows, and aligns `synced_trail_len` with `trail`.
    pub fn rollback_to(&mut self, mark: usize, trail: &trail::Trail) {
        self.rollback_to_checkpoint(mark, trail.len());
    }

    /// Rolls cached column boxes and incremental row activities back to `mark` without
    /// queueing loosened rows, restoring `synced_trail_len` explicitly to a saved checkpoint.
    pub fn rollback_to_checkpoint(&mut self, mark: usize, synced_trail_len: usize) {
        while self.undo_log.len() > mark {
            let Some((col, old_box)) = self.undo_log.pop() else {
                break;
            };
            self.restore_col_box_without_enqueue(col, old_box);
        }
        self.linear_queue.clear();
        self.ind_queue.clear();
        self.card_queue.clear();
        self.col_struct_queue.clear();
        self.synced_trail_len = synced_trail_len;
    }

    /// Re-synchronizes cached row activities and dirty queues after trail
    /// forward steps or rollbacks without stale residuals.
    pub fn sync_from_trail(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        let new_len = trail.len();
        if new_len >= self.synced_trail_len {
            let mut cursor = self.synced_trail_len;
            let entries = trail.entries();
            while let Some(entry) = entries.get(cursor) {
                if let Some(&new_box) = target.get(entry.column.slot()) {
                    self.apply_col_change(entry.column, new_box);
                }
                cursor = cursor.saturating_add(1);
            }
        } else {
            // Trail shrank due to backtrack: restore modified columns against cache.
            for slot in 0..self.boxes_cache.len().min(target.len()) {
                let Some(&old_box) = self.boxes_cache.get(slot) else {
                    continue;
                };
                let Some(&new_box) = target.get(slot) else {
                    continue;
                };
                if old_box != new_box
                    && let Some(spec) = self.model.columns().get(slot)
                {
                    let widened = new_box.lower < old_box.lower || new_box.upper > old_box.upper;
                    if widened {
                        self.restore_col_box_without_enqueue(spec.id, new_box);
                    } else {
                        self.apply_col_change(spec.id, new_box);
                    }
                }
            }
        }
        self.synced_trail_len = new_len;
    }

    /// Runs sparse fixpoint propagation over linear rows, native indicators,
    /// native cardinalities, cliques, and binary implications metered on `clock`.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> PropagateOutcome {
        self.sync_from_trail(trail);
        let mut applied = 0_usize;

        while !self.linear_queue.is_empty()
            || !self.ind_queue.is_empty()
            || !self.card_queue.is_empty()
            || !self.col_struct_queue.is_empty()
        {
            if clock.is_frame_expired() {
                return PropagateOutcome::BudgetExpired { applied };
            }

            if let Some(row_slot) = pop_first(&mut self.linear_queue) {
                match self.propagate_linear_row(row_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict(cid) => {
                        return PropagateOutcome::Conflict { constraint: cid };
                    }
                }
                continue;
            }

            if let Some(ind_slot) = pop_first(&mut self.ind_queue) {
                match self.propagate_indicator(ind_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict(cid) => {
                        return PropagateOutcome::Conflict { constraint: cid };
                    }
                }
                continue;
            }

            if let Some(card_slot) = pop_first(&mut self.card_queue) {
                match self.propagate_cardinality(card_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict(cid) => {
                        return PropagateOutcome::Conflict { constraint: cid };
                    }
                }
                continue;
            }

            if let Some(col) = pop_first(&mut self.col_struct_queue) {
                match self.propagate_structure_col(col, trail, st, level, lineage, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict(cid) => {
                        return PropagateOutcome::Conflict { constraint: cid };
                    }
                }
            }
        }

        PropagateOutcome::Consistent { applied }
    }

    fn apply_col_change(&mut self, col: column::Id, new_box: trail::ColBox) {
        let slot = col.slot();
        let Some(&old_box) = self.boxes_cache.get(slot) else {
            return;
        };
        if old_box == new_box {
            return;
        }
        self.undo_log.push((col, old_box));
        self.adjust_col_activities(col, old_box, new_box, true);
    }

    fn restore_col_box_without_enqueue(&mut self, col: column::Id, target_box: trail::ColBox) {
        let slot = col.slot();
        let Some(&old_box) = self.boxes_cache.get(slot) else {
            return;
        };
        if old_box == target_box {
            return;
        }
        self.adjust_col_activities(col, old_box, target_box, false);
    }

    fn adjust_col_activities(
        &mut self,
        col: column::Id,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
        enqueue: bool,
    ) {
        let slot = col.slot();
        if let Some(cell) = self.boxes_cache.get_mut(slot) {
            *cell = new_box;
        }

        for entry in self.model.col_linear_entries(col) {
            if let Some(act) = self.linear_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term(entry.coeff, old_box, new_box) {
                    *act = RowActivity::compute(
                        self.model.linear_terms(entry.row_slot),
                        &self.boxes_cache,
                    );
                }
                if enqueue {
                    self.linear_queue.insert(entry.row_slot);
                }
            }
        }

        if enqueue {
            for &ind_slot in self.model.literal_indicator_slots(col) {
                self.ind_queue.insert(ind_slot);
            }
        }

        for entry in self.model.col_indicator_payload_entries(col) {
            if let Some(act) = self.ind_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term(entry.coeff, old_box, new_box) {
                    *act = RowActivity::compute(
                        self.model.indicator_terms(entry.row_slot),
                        &self.boxes_cache,
                    );
                }
                if enqueue {
                    self.ind_queue.insert(entry.row_slot);
                }
            }
        }

        for &card_slot in self.model.col_cardinality_slots(col) {
            if let Some(ca) = self.card_act.get_mut(card_slot) {
                if CardActivity::is_one(old_box) != CardActivity::is_one(new_box) {
                    if CardActivity::is_one(new_box) {
                        ca.fixed_ones = ca.fixed_ones.saturating_add(1);
                    } else {
                        ca.fixed_ones = ca.fixed_ones.saturating_sub(1);
                    }
                }
                if CardActivity::can_be_one(old_box) != CardActivity::can_be_one(new_box) {
                    if CardActivity::can_be_one(new_box) {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_add(1);
                    } else {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_sub(1);
                    }
                }
                if enqueue {
                    self.card_queue.insert(card_slot);
                }
            }
        }

        if enqueue {
            self.col_struct_queue.insert(col);
        }
    }

    fn apply_literal(
        &mut self,
        trail: &mut trail::Trail,
        lit: trail::Literal,
        reason: trail::TrailReason,
    ) -> Result<usize, ()> {
        match trail.propagate(lit, reason) {
            Ok(trail::TightenOutcome::Tightened) => {
                if let Some(new_box) = trail.box_of(lit.column) {
                    self.apply_col_change(lit.column, new_box);
                }
                self.synced_trail_len = trail.len();
                Ok(1)
            }
            Ok(trail::TightenOutcome::Unchanged) => Ok(0),
            Ok(trail::TightenOutcome::Conflict) | Err(_) => Err(()),
        }
    }

    fn propagate_linear_row(
        &mut self,
        row_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(spec) = self.model.linear_rows().get(row_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(act) = self.linear_act.get(row_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        if act.overflow_terms > 0 {
            return StepOutcome::Ok(0);
        }
        if act.is_infeasible(spec.range) {
            return StepOutcome::Conflict(Some(spec.id));
        }
        let (row_lo, row_hi) = spec.range.bounds();
        let max_sp = self.linear_max_spreads.get(row_slot).copied().flatten();
        let check_hi = row_hi.filter(|&u| {
            act.free_min <= 1
                && (act.free_max > 0 || act.max_finite > i128::from(u))
                && (act.free_min > 0
                    || max_sp.is_none_or(|ms| i128::from(u).saturating_sub(act.min_finite) < ms))
        });
        let check_lo = row_lo.filter(|&l| {
            act.free_max <= 1
                && (act.free_min > 0 || act.min_finite < i128::from(l))
                && (act.free_max > 0
                    || max_sp.is_none_or(|ms| act.max_finite.saturating_sub(i128::from(l)) < ms))
        });
        if check_hi.is_none() && check_lo.is_none() {
            return StepOutcome::Ok(0);
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(spec.len.max(1)).unwrap_or(u64::MAX),
        );
        let terms_len = spec.len;
        let mut added = 0_usize;
        for idx in 0..terms_len {
            let Some(&term) = self.model.linear_terms(row_slot).get(idx) else {
                continue;
            };
            let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(cur_act) = self.linear_act.get(row_slot).copied() else {
                continue;
            };
            if let Some(lit) = derive_bound_literal(term, cbox, cur_act, spec.range) {
                match self.apply_literal(trail, lit, trail::TrailReason::Constraint { id: spec.id })
                {
                    Ok(n) => added = added.saturating_add(n),
                    Err(()) => return StepOutcome::Conflict(Some(spec.id)),
                }
            }
        }

        StepOutcome::Ok(added)
    }

    fn propagate_indicator(
        &mut self,
        ind_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(ind) = self.model.indicators().get(ind_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(lit_box) = self.boxes_cache.get(ind.literal.slot()).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(act) = self.ind_act.get(ind_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ind.len.saturating_add(1)).unwrap_or(u64::MAX),
        );

        let active_lit = trail::Literal::from_indicator(ind.literal, ind.active_on);
        let inactive_lit = trail::Literal::from_indicator(ind.literal, ind.active_on.other());
        let lit_is_active = active_lit.holds_in(lit_box);
        let lit_is_inactive = inactive_lit.holds_in(lit_box);
        let payload_infeasible = act.is_infeasible(ind.range);
        let payload_guaranteed = act.always_satisfied(ind.range);

        let mut added = 0_usize;

        if ind.mode.includes_if() && payload_infeasible {
            match self.apply_literal(
                trail,
                inactive_lit,
                trail::TrailReason::Constraint { id: ind.id },
            ) {
                Ok(n) => added = added.saturating_add(n),
                Err(()) => return StepOutcome::Conflict(Some(ind.id)),
            }
        }

        if ind.mode.includes_only_if() && payload_guaranteed {
            match self.apply_literal(
                trail,
                active_lit,
                trail::TrailReason::Constraint { id: ind.id },
            ) {
                Ok(n) => added = added.saturating_add(n),
                Err(()) => return StepOutcome::Conflict(Some(ind.id)),
            }
        }

        if lit_is_active && ind.mode.includes_if() {
            if payload_infeasible {
                return StepOutcome::Conflict(Some(ind.id));
            }
            for idx in 0..ind.len {
                let Some(&term) = self.model.indicator_terms(ind_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                    continue;
                };
                let Some(cur_act) = self.ind_act.get(ind_slot).copied() else {
                    continue;
                };
                if let Some(lit) = derive_bound_literal(term, cbox, cur_act, ind.range) {
                    match self.apply_literal(
                        trail,
                        lit,
                        trail::TrailReason::Constraint { id: ind.id },
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::Conflict(Some(ind.id)),
                    }
                }
            }
        }

        if lit_is_inactive && ind.mode.includes_only_if() && payload_guaranteed {
            return StepOutcome::Conflict(Some(ind.id));
        }

        StepOutcome::Ok(added)
    }

    fn propagate_cardinality(
        &mut self,
        card_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(card) = self.model.cardinalities().get(card_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(ca) = self.card_act.get(card_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(card.len.max(1)).unwrap_or(u64::MAX),
        );

        let needs_at_most = matches!(
            card.sense,
            constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
        );
        let needs_at_least = matches!(
            card.sense,
            constraint::CardinalitySense::AtLeast | constraint::CardinalitySense::Equal
        );

        if needs_at_most && ca.fixed_ones > card.rhs {
            return StepOutcome::Conflict(Some(card.id));
        }
        if needs_at_least && ca.max_possible_ones < card.rhs {
            return StepOutcome::Conflict(Some(card.id));
        }

        let mut added = 0_usize;
        if needs_at_most && ca.fixed_ones == card.rhs {
            for idx in 0..card.len {
                let Some(&col) = self.model.cardinality_columns(card_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !CardActivity::is_one(cbox) && CardActivity::can_be_one(cbox) {
                    match self.apply_literal(
                        trail,
                        trail::Literal::upper(col, 0),
                        trail::TrailReason::Constraint { id: card.id },
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::Conflict(Some(card.id)),
                    }
                }
            }
        }

        if needs_at_least && ca.max_possible_ones == card.rhs {
            for idx in 0..card.len {
                let Some(&col) = self.model.cardinality_columns(card_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !CardActivity::is_one(cbox) && CardActivity::can_be_one(cbox) {
                    match self.apply_literal(
                        trail,
                        trail::Literal::lower(col, 1),
                        trail::TrailReason::Constraint { id: card.id },
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::Conflict(Some(card.id)),
                    }
                }
            }
        }

        StepOutcome::Ok(added)
    }

    fn propagate_structure_col(
        &mut self,
        col: column::Id,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
            return StepOutcome::Ok(0);
        };
        let mut added = 0_usize;

        for &edge_idx in st.implications.edges_of(col) {
            if clock.is_frame_expired() {
                break;
            }
            let Some(&edge) = st.implications.edges().get(edge_idx) else {
                continue;
            };
            clock.record(clock::CounterFamily::Propagation, 1);
            if !structure::is_valid_at(edge.validity, level, lineage) {
                continue;
            }
            if edge.trigger.holds_in(cbox) {
                match self.apply_literal(
                    trail,
                    edge.implied,
                    trail::TrailReason::Implication { trigger: col },
                ) {
                    Ok(n) => added = added.saturating_add(n),
                    Err(()) => return StepOutcome::Conflict(edge.support),
                }
            }
        }

        if cbox.fixed_value().is_some() {
            for &clique_idx in st.cliques.cliques_of(col) {
                if clock.is_frame_expired() {
                    break;
                }
                let Some(rec) = st.cliques.records().get(clique_idx) else {
                    continue;
                };
                if rec.sense == structure::CliqueSense::AtMostOne {
                    let col_holds = rec
                        .members
                        .binary_search_by_key(&col, |m| m.column)
                        .ok()
                        .is_some_and(|hit| {
                            let start = hit.saturating_sub(1);
                            let end = hit.saturating_add(2).min(rec.members.len());
                            rec.members
                                .get(start..end)
                                .unwrap_or(&[])
                                .iter()
                                .any(|m| m.column == col && m.to_trail_literal().holds_in(cbox))
                        });
                    if !col_holds {
                        continue;
                    }
                }
                clock.record(
                    clock::CounterFamily::Propagation,
                    u64::try_from(rec.members.len()).unwrap_or(u64::MAX),
                );
                if !structure::is_valid_at(rec.validity, level, lineage) {
                    continue;
                }

                let mut true_count = 0_usize;
                let mut non_false = 0_usize;
                let mut unique_non_false = None;
                for &member in &rec.members {
                    let lit = member.to_trail_literal();
                    let Some(&mbox) = self.boxes_cache.get(member.column.slot()) else {
                        non_false = non_false.saturating_add(1);
                        continue;
                    };
                    if lit.holds_in(mbox) {
                        true_count = true_count.saturating_add(1);
                    }
                    if !lit.falsified_by(mbox) {
                        non_false = non_false.saturating_add(1);
                        unique_non_false = Some(member);
                    }
                }
                if true_count > 1 {
                    return StepOutcome::Conflict(rec.support);
                }
                if rec.sense == structure::CliqueSense::ExactlyOne {
                    if non_false == 0 {
                        return StepOutcome::Conflict(rec.support);
                    }
                    if non_false == 1
                        && let Some(only) = unique_non_false
                    {
                        let reason = match rec.support {
                            Some(id) => trail::TrailReason::Constraint { id },
                            None => trail::TrailReason::Implication { trigger: col },
                        };
                        match self.apply_literal(trail, only.to_trail_literal(), reason) {
                            Ok(n) => added = added.saturating_add(n),
                            Err(()) => return StepOutcome::Conflict(rec.support),
                        }
                    }
                }
                if true_count == 1 {
                    for &member in &rec.members {
                        let lit = member.to_trail_literal();
                        let Some(&mbox) = self.boxes_cache.get(member.column.slot()) else {
                            continue;
                        };
                        if !lit.holds_in(mbox) && !lit.falsified_by(mbox) {
                            let neg = member.negated().to_trail_literal();
                            let reason = match rec.support {
                                Some(id) => trail::TrailReason::Constraint { id },
                                None => trail::TrailReason::Implication { trigger: col },
                            };
                            match self.apply_literal(trail, neg, reason) {
                                Ok(n) => added = added.saturating_add(n),
                                Err(()) => return StepOutcome::Conflict(rec.support),
                            }
                        }
                    }
                }
            }
        }

        StepOutcome::Ok(added)
    }
}

fn compute_row_max_spread(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Option<i128> {
    let mut max_spread = 0_i128;
    for term in terms {
        if term.coeff == 0 {
            continue;
        }
        let cbox = boxes.get(term.column.slot())?;
        let lo = cbox.lower.finite()?;
        let hi = cbox.upper.finite()?;
        let width = i128::from(hi).checked_sub(i128::from(lo))?;
        let abs_c = i128::from(term.coeff).checked_abs()?;
        let spread = abs_c.checked_mul(width)?;
        if spread > max_spread {
            max_spread = spread;
        }
    }

    Some(max_spread)
}

enum StepOutcome {
    Ok(usize),
    Conflict(Option<constraint::Id>),
}

fn pop_first<T: Ord + Copy>(set: &mut BTreeSet<T>) -> Option<T> {
    let first = set.iter().next().copied()?;
    set.remove(&first);

    Some(first)
}

fn derive_bound_literal(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: RowActivity,
    range: domain::Range,
) -> Option<trail::Literal> {
    if term.coeff == 0 {
        return None;
    }
    let is_int = cbox.integrality == column::Integrality::Integer;
    let a = i128::from(term.coeff);
    let (lo, hi) = range.bounds();

    // Derive bound from `a * x + rest >= lo`:
    if let Some(min_req) = lo
        && let Some(rest_max) = act.residual_max(term.coeff, cbox)
    {
        let num = i128::from(min_req).checked_sub(rest_max)?;
        if a > 0 {
            let raw = if is_int {
                div_ceil_i128(num, a)?
            } else {
                div_floor_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_floor_i128(neg_num, neg_a)?
            } else {
                div_ceil_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    // Derive bound from `a * x + rest <= hi`:
    if let Some(max_req) = hi
        && let Some(rest_min) = act.residual_min(term.coeff, cbox)
    {
        let num = i128::from(max_req).checked_sub(rest_min)?;
        if a > 0 {
            let raw = if is_int {
                div_floor_i128(num, a)?
            } else {
                div_ceil_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_ceil_i128(neg_num, neg_a)?
            } else {
                div_floor_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    None
}

fn accept_candidate_bound(lit: trail::Literal, cbox: trail::ColBox) -> bool {
    if lit.holds_in(cbox) {
        return false;
    }
    if cbox.integrality == column::Integrality::Integer {
        return true;
    }

    // Continuous FBBT requires meaningful relative domain reduction to avoid slow linear cycling
    // across wide continuous bounds, while always preserving initial finite bounds, fixings, and
    // immediate conflicts.
    match lit.side {
        domain::Side::Lower => {
            if let Some(hi) = cbox.upper.finite()
                && lit.value >= hi
            {
                return true;
            }
            let Some(cur_lo) = cbox.lower.finite() else {
                return true;
            };
            let gain = i128::from(lit.value).saturating_sub(i128::from(cur_lo));
            let scale = match cbox.upper.finite() {
                Some(hi) => i128::from(hi).saturating_sub(i128::from(cur_lo)),
                None => i128::from(cur_lo).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
        domain::Side::Upper => {
            if let Some(lo) = cbox.lower.finite()
                && lit.value <= lo
            {
                return true;
            }
            let Some(cur_hi) = cbox.upper.finite() else {
                return true;
            };
            let gain = i128::from(cur_hi).saturating_sub(i128::from(lit.value));
            let scale = match cbox.lower.finite() {
                Some(lo) => i128::from(cur_hi).saturating_sub(i128::from(lo)),
                None => i128::from(cur_hi).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
    }
}

fn div_floor_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }

    Some(num.div_euclid(den))
}

fn div_ceil_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};

    use crate::kernel::{model, propagation, structure, trail};

    #[test]
    fn rounding_direction_and_indicator_cardinality_propagation_work_uniformly() {
        let mut mb = builder::Builder::new();
        let ci = mb.add_integer(-10, 10).unwrap();
        let cc = mb
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let sw = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let payload = mb.add_integer(0, 10).unwrap();

        mb.add_linear_domain(
            vec![(ci, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(cc, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // When payload == 0 (invalid if >= 3), ActiveOn::One indicator must force sw == 0.
        mb.add_indicator_domain(
            sw,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(payload, 1)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb.add_cardinality(
            vec![b0, b1],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(ci, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        let level0 = objective::LevelId::new(0);
        let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // Integer rounds inward (`ci <= 2`), continuous rounds outward (`cc <= 3`).
        assert_eq!(tr.box_of(ci).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(tr.box_of(cc).unwrap().upper, domain::Endpoint::Finite(3));

        // Fix payload <= 5 -> falsifies payload >= 6 -> forces sw == 0 via contrapositive indicator.
        let _ = tr.push_decision(trail::Literal::upper(payload, 5)).unwrap();
        let _ = tr
            .propagate(trail::Literal::lower(b0, 1), trail::TrailReason::Decision)
            .unwrap();
        let out2 = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), Some(0));
        // Cardinality b0 + b1 <= 1 with b0 == 1 fixes b1 == 0!
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), Some(0));

        // Rollback clears propagated indicator/cardinality deductions cleanly.
        tr.undo_decision().unwrap();
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), None);
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), None);
    }

    #[test]
    fn continuous_fbbt_cycle_converges_without_trail_explosion() {
        let mut mb = builder::Builder::new();
        let hi_bound = 1_000_000_000_i64;
        let c0 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let c1 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let tag = constraint::Tag::new(0);
        // Slow contraction cycle: c0 <= c1 - 1 and c1 <= c0 (takes 10^9 unit decrements without
        // relative progress hysteresis).
        mb.add_linear_domain(
            vec![(c0, 1), (c1, -1)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(c1, 1), (c0, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(c0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert!(tr.len() < 16, "unexpected trail growth: {}", tr.len());
    }

    #[test]
    fn idle_worker_mark_and_rollback_restores_boxes_and_clears_queues() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let tr_root = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr_root);
        let baseline_act = prop.linear_act.clone();
        let baseline_boxes = prop.boxes_cache.clone();

        let mut tr = trail::Trail::from_model(&km);
        let tr_mark = tr.mark();
        let prop_mark = prop.mark();

        // Node 1: fixes x0 = 1 -> propagates x1 = 0 -> propagates x2 = 1.
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));

        tr.rollback_to(tr_mark);
        prop.rollback_to(prop_mark, &tr);
        assert_eq!(prop.linear_act, baseline_act);
        assert_eq!(prop.boxes_cache, baseline_boxes);
        assert!(prop.linear_queue.is_empty());

        // Node 2: longer trail of decisions + rollback.
        let tr_mark2 = tr.mark();
        let prop_mark2 = prop.mark();
        let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        tr.rollback_to(tr_mark2);
        prop.rollback_to(prop_mark2, &tr);
        assert_eq!(prop.linear_act, baseline_act);
        assert_eq!(prop.boxes_cache, baseline_boxes);
        assert!(prop.linear_queue.is_empty());
    }

    #[test]
    fn rollback_to_checkpoint_preserves_mid_trail_synced_len_for_sibling_branches() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        // x0 + x1 <= 1 and x2 + x3 == 1: parent x0 = 1 leaves x2 and x3 open for child branches.
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 1), (x3, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        let parent_dec = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        assert_eq!(parent_dec, trail::TightenOutcome::Tightened);
        let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(!prop.has_pending_work());

        let parent_tr_mark = tr.mark();
        let parent_prop_mark = prop.mark();
        let parent_synced_len = prop.synced_trail_len();
        let parent_boxes = tr.boxes().to_vec();

        // Branch child 1 on x2 = 1 -> x3 = 0, then roll back to parent checkpoint.
        let c1_dec = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap();
        assert_eq!(c1_dec, trail::TightenOutcome::Tightened);
        let out_c1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out_c1,
            propagation::PropagateOutcome::Consistent { .. }
        ));

        tr.rollback_to(parent_tr_mark);
        prop.rollback_to_checkpoint(parent_prop_mark, parent_synced_len);
        assert_eq!(prop.synced_trail_len(), parent_synced_len);
        assert_eq!(prop.boxes_cache, parent_boxes);
        assert!(!prop.has_pending_work());

        // Sibling branch x3 = 1 -> x2 = 0 from parent checkpoint matches fresh propagation exactly.
        let c2_dec = tr.push_decision(trail::Literal::lower(x3, 1)).unwrap();
        assert_eq!(c2_dec, trail::TightenOutcome::Tightened);
        let out_c2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);

        let mut fresh_tr = trail::Trail::from_model(&km);
        let mut fresh_prop = propagation::Propagation::new_idle(Arc::clone(&km));
        fresh_prop.sync_root_boxes_idle(&fresh_tr);
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x0, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let _ = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x3, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let out_fresh = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(out_c2, out_fresh);
        assert_eq!(tr.boxes(), fresh_tr.boxes());
    }
}
