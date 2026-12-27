//! Constraint-family propagation rules for linear rows, indicators, cardinalities, cliques, and implications.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::util;

use super::activity;
use super::bounds;
use super::engine;
use crate::kernel::trail;

mod structural;

impl super::Propagation {
    pub(super) fn propagate_linear_row(
        &mut self,
        row_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        let Some(spec) = self.model.linear_rows().get(row_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let Some(act) = self.activities.linear_act.get(row_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        if act.overflow_terms > 0 {
            return bounds::StepOutcome::Ok(0);
        }
        if act.is_infeasible(spec.range) {
            return bounds::StepOutcome::constraint_conflict(spec.id);
        }
        let Some(row_reach) = self.activities.linear_reach.get(row_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let reach = row_reach.max(&self.sync.boxes_cache);
        let (check_lo, check_hi) = tightening_sides(act, spec.range, reach);
        if check_hi.is_none() && check_lo.is_none() {
            return bounds::StepOutcome::Ok(0);
        }
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(spec.len.max(1)),
        );
        let (row_lo, row_hi) = spec.range.bounds();
        let mut added = 0_usize;
        // The scan also measures the row's reach, so the gate above stays exact until a term
        // other than the widest widens.
        let mut scan = activity::ReachScan::default();
        let mut cur_act = act;
        let (mut active_lo, mut active_hi) = (check_lo, check_hi);
        let mut gate = activity::ScanGate::new(act, active_lo, active_hi);
        let mut cur_infeasible = false;
        let super::Propagation {
            model,
            sync,
            activities,
            queues,
            ..
        } = self;
        let terms = model.linear_terms(row_slot);
        for &term in terms {
            let Some(&cbox) = sync.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            // Fixed columns have zero spread and cannot tighten while the row remains feasible.
            if !cur_infeasible && cbox.fixed_value().is_some() {
                continue;
            }
            let mut reach = activity::BoxReach::new(cbox).of_term(term.coeff);
            if gate.admits(reach)
                && let Some(lit) =
                    bounds::derive_bound_literal_checked(term, cbox, cur_act, active_lo, active_hi)
            {
                match engine::apply_literal_parts(
                    model,
                    sync,
                    activities,
                    queues,
                    trail,
                    engine::LiteralStep {
                        lit,
                        reason: trail::TrailReason::Constraint { id: spec.id },
                    },
                    clock,
                ) {
                    Ok(bounds::ApplyOutcome::Applied(n)) => {
                        if n > 0 {
                            added = added.saturating_add(n);
                            if let Some(&updated_act) = activities.linear_act.get(row_slot) {
                                cur_act = updated_act;
                            }
                            if let Some(&updated) = sync.boxes_cache.get(term.column.slot()) {
                                reach = activity::BoxReach::new(updated).of_term(term.coeff);
                            }
                            // Mid-scan tightening can enable the opposite row bound or push the
                            // row infeasible (which a subsequent fixed column must detect).
                            active_lo = row_lo;
                            active_hi = row_hi;
                            cur_infeasible = cur_act.is_infeasible(spec.range);
                            gate = activity::ScanGate::new(cur_act, active_lo, active_hi);
                        }
                    }
                    Ok(bounds::ApplyOutcome::Conflict) => {
                        return bounds::StepOutcome::constraint_conflict(spec.id);
                    }
                    Err(err) => return bounds::StepOutcome::Invariant(err),
                }
            }
            scan.add_term(term, reach);
        }
        finish_linear_row_scan(
            row_slot,
            spec.range,
            cur_act,
            added,
            cur_infeasible,
            scan.finish(),
            sync,
            activities,
            queues,
        );
        bounds::StepOutcome::Ok(added)
    }

    pub(super) fn propagate_indicator(
        &mut self,
        ind_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        let Some(ind) = self.model.indicators().get(ind_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let Some(lit_box) = self.sync.boxes_cache.get(ind.literal.slot()).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let Some(act) = self.activities.ind_act.get(ind_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(ind.len.saturating_add(1)),
        );

        let active_lit = trail::Literal::from_indicator(ind.literal, ind.active_on);
        let inactive_lit = trail::Literal::from_indicator(ind.literal, ind.active_on.other());
        let lit_is_active = active_lit.holds_in(lit_box);
        let lit_is_inactive = inactive_lit.holds_in(lit_box);
        let payload_infeasible = act.is_infeasible(ind.range);
        let payload_guaranteed = act.always_satisfied(ind.range);

        let mut added = 0_usize;

        if ind.mode.includes_if() && payload_infeasible {
            match self.force_literal(ind.id, inactive_lit, trail, clock) {
                bounds::StepOutcome::Ok(n) => added = added.saturating_add(n),
                stop => return stop,
            }
        }
        if ind.mode.includes_only_if() && payload_guaranteed {
            match self.force_literal(ind.id, active_lit, trail, clock) {
                bounds::StepOutcome::Ok(n) => added = added.saturating_add(n),
                stop => return stop,
            }
        }

        if lit_is_active && ind.mode.includes_if() {
            if payload_infeasible {
                return bounds::StepOutcome::constraint_conflict(ind.id);
            }
            match self.propagate_payload(ind_slot, ind.id, ind.range, trail, clock) {
                bounds::StepOutcome::Ok(n) => added = added.saturating_add(n),
                stop => return stop,
            }
        }
        if lit_is_inactive && ind.mode.includes_only_if() {
            if payload_guaranteed {
                return bounds::StepOutcome::constraint_conflict(ind.id);
            }
            if let Some(negated) = self.negated_payload_range(ind_slot, ind.range) {
                match self.propagate_payload(ind_slot, ind.id, negated, trail, clock) {
                    bounds::StepOutcome::Ok(n) => added = added.saturating_add(n),
                    stop => return stop,
                }
            }
        }

        bounds::StepOutcome::Ok(added)
    }

    fn force_literal(
        &mut self,
        id: constraint::Id,
        lit: trail::Literal,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        match self.apply_literal(trail, lit, trail::TrailReason::Constraint { id }, clock) {
            Ok(bounds::ApplyOutcome::Applied(n)) => bounds::StepOutcome::Ok(n),
            Ok(bounds::ApplyOutcome::Conflict) => bounds::StepOutcome::constraint_conflict(id),
            Err(err) => bounds::StepOutcome::Invariant(err),
        }
    }

    /// Range the payload must take when the indicator is off, or `None` when the complement of
    /// `range` is not a closed integer range.
    fn negated_payload_range(
        &self,
        ind_slot: usize,
        range: domain::Range,
    ) -> Option<domain::Range> {
        let boxes = &self.sync.boxes_cache;
        let all_int = self.model.indicator_terms(ind_slot).iter().all(|t| {
            t.coeff == 0
                || boxes
                    .get(t.column.slot())
                    .is_some_and(|b| b.integrality == column::Integrality::Integer)
        });
        if !all_int {
            return None;
        }
        match range {
            domain::Range::AtLeast(lo) => lo.checked_sub(1).map(domain::Range::AtMost),
            domain::Range::AtMost(hi) => hi.checked_add(1).map(domain::Range::AtLeast),
            _ => None,
        }
    }

    /// Tightens the payload columns of indicator `ind_slot` against `range`.
    fn propagate_payload(
        &mut self,
        ind_slot: usize,
        id: constraint::Id,
        range: domain::Range,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        let super::Propagation {
            model,
            sync,
            activities,
            queues,
            ..
        } = self;
        let Some(mut act) = activities.ind_act.get(ind_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let mut added = 0_usize;
        for &term in model.indicator_terms(ind_slot) {
            let Some(&cbox) = sync.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(lit) = bounds::derive_bound_literal(term, cbox, act, range) else {
                continue;
            };
            let step = engine::LiteralStep {
                lit,
                reason: trail::TrailReason::Constraint { id },
            };
            match engine::apply_literal_parts(model, sync, activities, queues, trail, step, clock) {
                Ok(bounds::ApplyOutcome::Applied(n)) => {
                    if n > 0 {
                        added = added.saturating_add(n);
                        if let Some(&updated) = activities.ind_act.get(ind_slot) {
                            act = updated;
                        }
                    }
                }
                Ok(bounds::ApplyOutcome::Conflict) => {
                    return bounds::StepOutcome::constraint_conflict(id);
                }
                Err(err) => return bounds::StepOutcome::Invariant(err),
            }
        }
        bounds::StepOutcome::Ok(added)
    }

    pub(super) fn propagate_cardinality(
        &mut self,
        card_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        let Some(card) = self.model.cardinalities().get(card_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        let Some(ca) = self.activities.card_act.get(card_slot).copied() else {
            return bounds::StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(card.len.max(1)),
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
            return bounds::StepOutcome::constraint_conflict(card.id);
        }
        if needs_at_least && ca.max_possible_ones < card.rhs {
            return bounds::StepOutcome::constraint_conflict(card.id);
        }

        let mut added = 0_usize;
        if needs_at_most && ca.fixed_ones == card.rhs {
            let super::Propagation {
                model,
                sync,
                activities,
                queues,
                ..
            } = self;
            for &col in model.cardinality_columns(card_slot) {
                let Some(&cbox) = sync.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !activity::CardActivity::is_one(cbox) && activity::CardActivity::can_be_one(cbox)
                {
                    match engine::apply_literal_parts(
                        model,
                        sync,
                        activities,
                        queues,
                        trail,
                        engine::LiteralStep {
                            lit: trail::Literal::upper(col, 0),
                            reason: trail::TrailReason::Constraint { id: card.id },
                        },
                        clock,
                    ) {
                        Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                        Ok(bounds::ApplyOutcome::Conflict) => {
                            return bounds::StepOutcome::constraint_conflict(card.id);
                        }
                        Err(err) => return bounds::StepOutcome::Invariant(err),
                    }
                }
            }
        }

        if needs_at_least && ca.max_possible_ones == card.rhs {
            let super::Propagation {
                model,
                sync,
                activities,
                queues,
                ..
            } = self;
            for &col in model.cardinality_columns(card_slot) {
                let Some(&cbox) = sync.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !activity::CardActivity::is_one(cbox) && activity::CardActivity::can_be_one(cbox)
                {
                    match engine::apply_literal_parts(
                        model,
                        sync,
                        activities,
                        queues,
                        trail,
                        engine::LiteralStep {
                            lit: trail::Literal::lower(col, 1),
                            reason: trail::TrailReason::Constraint { id: card.id },
                        },
                        clock,
                    ) {
                        Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                        Ok(bounds::ApplyOutcome::Conflict) => {
                            return bounds::StepOutcome::constraint_conflict(card.id);
                        }
                        Err(err) => return bounds::StepOutcome::Invariant(err),
                    }
                }
            }
        }

        bounds::StepOutcome::Ok(added)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_linear_row_scan(
    row_slot: usize,
    range: domain::Range,
    cur_act: activity::RowActivity,
    added: usize,
    cur_infeasible: bool,
    scanned: activity::RowReach,
    sync: &super::state::TrailSyncCache,
    activities: &mut super::state::ActivityStore,
    queues: &mut super::state::DirtyQueues,
) {
    if let Some(row) = activities.linear_reach.get_mut(row_slot) {
        *row = scanned;
    }
    // The scan's own tightenings requeued this row; drop that when nothing is left to derive.
    if added > 0
        && !cur_infeasible
        && tightening_sides(cur_act, range, scanned.max(&sync.boxes_cache)) == (None, None)
    {
        queues.linear_queue.remove(row_slot);
    }
}

/// Row sides `(lower, upper)` that can still tighten a term, given the row's reach.
#[inline]
fn tightening_sides(
    act: activity::RowActivity,
    range: domain::Range,
    reach: i128,
) -> (Option<i64>, Option<i64>) {
    let (row_lo, row_hi) = range.bounds();
    let check_lo = row_lo.filter(|&l| {
        act.free_max <= 1
            && (act.free_min > 0 || act.min_finite < i128::from(l))
            && (act.free_max > 0
                || reach == i128::MAX
                || act.max_finite.saturating_sub(i128::from(l)) < reach)
    });
    let check_hi = row_hi.filter(|&u| {
        act.free_min <= 1
            && (act.free_max > 0 || act.max_finite > i128::from(u))
            && (act.free_min > 0
                || reach == i128::MAX
                || i128::from(u).saturating_sub(act.min_finite) < reach)
    });
    (check_lo, check_hi)
}
