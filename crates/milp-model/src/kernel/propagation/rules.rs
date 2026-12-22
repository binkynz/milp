//! Constraint-family propagation rules for linear rows, indicators, cardinalities, cliques, and implications.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::node as space_node;

use super::activity;
use super::bounds;
use super::engine;
use crate::kernel::{structure, trail};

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
        let (row_lo, row_hi) = spec.range.bounds();
        let max_sp = self
            .activities
            .linear_max_spreads
            .get(row_slot)
            .copied()
            .flatten();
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
            return bounds::StepOutcome::Ok(0);
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(spec.len.max(1)).unwrap_or(u64::MAX),
        );
        let mut added = 0_usize;
        // The scan also measures the row's current maximum term spread, so the gate above
        // stays exact until a fixed column or a widening makes it stale again.
        let mut scanned_spread = Some(0_i128);
        let mut cur_act = act;
        let mut active_lo = check_lo;
        let mut active_hi = check_hi;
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
            if !cur_infeasible && cbox.lower == cbox.upper && cbox.lower.finite().is_some() {
                continue;
            }
            let mut after = cbox;
            if let Some(lit) =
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
                            if let Some(&updated_box) = sync.boxes_cache.get(term.column.slot()) {
                                after = updated_box;
                            }
                            // Mid-scan tightening can enable the opposite row bound or push the
                            // row infeasible (which a subsequent fixed column must detect).
                            active_lo = row_lo;
                            active_hi = row_hi;
                            cur_infeasible = cur_act.is_infeasible(spec.range);
                        }
                    }
                    Ok(bounds::ApplyOutcome::Conflict) => {
                        return bounds::StepOutcome::constraint_conflict(spec.id);
                    }
                    Err(err) => return bounds::StepOutcome::Invariant(err),
                }
            }
            if let Some(cur_ms) = scanned_spread {
                scanned_spread = activity::term_spread(term.coeff, after).map(|sp| cur_ms.max(sp));
            }
        }
        if let Some(ub) = activities.linear_max_spreads.get_mut(row_slot) {
            *ub = scanned_spread;
        }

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
                clock,
            ) {
                Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                Ok(bounds::ApplyOutcome::Conflict) => {
                    return bounds::StepOutcome::constraint_conflict(ind.id);
                }
                Err(err) => return bounds::StepOutcome::Invariant(err),
            }
        }

        if ind.mode.includes_only_if() && payload_guaranteed {
            match self.apply_literal(
                trail,
                active_lit,
                trail::TrailReason::Constraint { id: ind.id },
                clock,
            ) {
                Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                Ok(bounds::ApplyOutcome::Conflict) => {
                    return bounds::StepOutcome::constraint_conflict(ind.id);
                }
                Err(err) => return bounds::StepOutcome::Invariant(err),
            }
        }

        if lit_is_active && ind.mode.includes_if() {
            if payload_infeasible {
                return bounds::StepOutcome::constraint_conflict(ind.id);
            }
            let Some(mut cur_act) = self.activities.ind_act.get(ind_slot).copied() else {
                return bounds::StepOutcome::Ok(added);
            };
            let super::Propagation {
                model,
                sync,
                activities,
                queues,
                ..
            } = self;
            for &term in model.indicator_terms(ind_slot) {
                let Some(&cbox) = sync.boxes_cache.get(term.column.slot()) else {
                    continue;
                };
                if let Some(lit) = bounds::derive_bound_literal(term, cbox, cur_act, ind.range) {
                    match engine::apply_literal_parts(
                        model,
                        sync,
                        activities,
                        queues,
                        trail,
                        engine::LiteralStep {
                            lit,
                            reason: trail::TrailReason::Constraint { id: ind.id },
                        },
                        clock,
                    ) {
                        Ok(bounds::ApplyOutcome::Applied(n)) => {
                            if n > 0 {
                                added = added.saturating_add(n);
                                if let Some(&updated_act) = activities.ind_act.get(ind_slot) {
                                    cur_act = updated_act;
                                }
                            }
                        }
                        Ok(bounds::ApplyOutcome::Conflict) => {
                            return bounds::StepOutcome::constraint_conflict(ind.id);
                        }
                        Err(err) => return bounds::StepOutcome::Invariant(err),
                    }
                }
            }
        }

        if lit_is_inactive && ind.mode.includes_only_if() {
            if payload_guaranteed {
                return bounds::StepOutcome::constraint_conflict(ind.id);
            }
            let terms = self.model.indicator_terms(ind_slot);
            let all_int = terms.iter().all(|t| {
                t.coeff == 0
                    || self
                        .sync
                        .boxes_cache
                        .get(t.column.slot())
                        .is_some_and(|b| b.integrality == column::Integrality::Integer)
            });
            let negated_range = if all_int {
                match ind.range {
                    domain::Range::AtLeast(lo) => lo.checked_sub(1).map(domain::Range::AtMost),
                    domain::Range::AtMost(hi) => hi.checked_add(1).map(domain::Range::AtLeast),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(neg_range) = negated_range
                && let Some(mut cur_act) = self.activities.ind_act.get(ind_slot).copied()
            {
                let super::Propagation {
                    model,
                    sync,
                    activities,
                    queues,
                    ..
                } = self;
                for &term in model.indicator_terms(ind_slot) {
                    let Some(&cbox) = sync.boxes_cache.get(term.column.slot()) else {
                        continue;
                    };
                    if let Some(lit) = bounds::derive_bound_literal(term, cbox, cur_act, neg_range)
                    {
                        match engine::apply_literal_parts(
                            model,
                            sync,
                            activities,
                            queues,
                            trail,
                            engine::LiteralStep {
                                lit,
                                reason: trail::TrailReason::Constraint { id: ind.id },
                            },
                            clock,
                        ) {
                            Ok(bounds::ApplyOutcome::Applied(n)) => {
                                if n > 0 {
                                    added = added.saturating_add(n);
                                    if let Some(&updated_act) = activities.ind_act.get(ind_slot) {
                                        cur_act = updated_act;
                                    }
                                }
                            }
                            Ok(bounds::ApplyOutcome::Conflict) => {
                                return bounds::StepOutcome::constraint_conflict(ind.id);
                            }
                            Err(err) => return bounds::StepOutcome::Invariant(err),
                        }
                    }
                }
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

    pub(super) fn propagate_structure_col(
        &mut self,
        col: column::Id,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> bounds::StepOutcome {
        self.propagate_structure_col_impl(col, trail, st, level, lineage, clock)
    }
}
