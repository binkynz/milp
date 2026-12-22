//! Constraint-family propagation rules for linear rows, indicators, cardinalities, cliques, and implications.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::node as space_node;

use super::activity;
use super::bounds;
use super::engine;
use crate::kernel::{structure, trail};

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
        let Some(&cbox) = self.sync.boxes_cache.get(col.slot()) else {
            return bounds::StepOutcome::Ok(0);
        };
        let mut added = 0_usize;

        for &edge_idx in st.implications.edges_of(col) {
            if clock.is_frame_expired() {
                return bounds::StepOutcome::BudgetExpired(added);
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
                    clock,
                ) {
                    Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                    Ok(bounds::ApplyOutcome::Conflict) => {
                        return bounds::StepOutcome::implication_conflict(edge.support, edge_idx);
                    }
                    Err(err) => return bounds::StepOutcome::Invariant(err),
                }
            }
        }

        if cbox.fixed_value().is_some() {
            for &clique_idx in st.cliques.cliques_of(col) {
                if clock.is_frame_expired() {
                    return bounds::StepOutcome::BudgetExpired(added);
                }
                let Some(rec) = st.cliques.records().get(clique_idx) else {
                    continue;
                };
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
                    // A falsified member propagates nothing in an at-most-one clique, and in
                    // an exactly-one clique only once a single member is left open.
                    if rec.sense == structure::CliqueSense::AtMostOne
                        || self.exactly_one_watches_open(clique_idx, &rec.members, clock)
                    {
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
                let mut first_true = None;
                let mut open_pos = [None, None];
                for (pos, &member) in rec.members.iter().enumerate() {
                    let lit = member.to_trail_literal();
                    let Some(&mbox) = self.sync.boxes_cache.get(member.column.slot()) else {
                        non_false = non_false.saturating_add(1);
                        continue;
                    };
                    if lit.holds_in(mbox) {
                        true_count = true_count.saturating_add(1);
                        first_true = first_true.or(Some(pos));
                    }
                    if !lit.falsified_by(mbox) {
                        non_false = non_false.saturating_add(1);
                        unique_non_false = Some(member);
                        if open_pos[0].is_none() {
                            open_pos[0] = Some(pos);
                        } else if open_pos[1].is_none() {
                            open_pos[1] = Some(pos);
                        }
                    }
                }
                if rec.sense == structure::CliqueSense::ExactlyOne
                    && let Some(w0) = first_true.or(open_pos[0])
                {
                    let w1 = open_pos[1].filter(|_| first_true.is_none()).unwrap_or(w0);
                    self.set_clique_watches(clique_idx, [w0, w1]);
                }
                if true_count > 1 {
                    return bounds::StepOutcome::clique_conflict(rec.support, clique_idx);
                }
                if rec.sense == structure::CliqueSense::ExactlyOne {
                    if non_false == 0 {
                        return bounds::StepOutcome::clique_conflict(rec.support, clique_idx);
                    }
                    if non_false == 1
                        && let Some(only) = unique_non_false
                    {
                        let reason = match rec.support {
                            Some(id) => trail::TrailReason::Constraint { id },
                            None => trail::TrailReason::Clique { index: clique_idx },
                        };
                        match self.apply_literal(trail, only.to_trail_literal(), reason, clock) {
                            Ok(bounds::ApplyOutcome::Applied(n)) => added = added.saturating_add(n),
                            Ok(bounds::ApplyOutcome::Conflict) => {
                                return bounds::StepOutcome::clique_conflict(
                                    rec.support,
                                    clique_idx,
                                );
                            }
                            Err(err) => return bounds::StepOutcome::Invariant(err),
                        }
                    }
                }
                if true_count == 1 {
                    for &member in &rec.members {
                        let lit = member.to_trail_literal();
                        let Some(&mbox) = self.sync.boxes_cache.get(member.column.slot()) else {
                            continue;
                        };
                        if !lit.holds_in(mbox) && !lit.falsified_by(mbox) {
                            let neg = member.negated().to_trail_literal();
                            let reason = match rec.support {
                                Some(id) => trail::TrailReason::Constraint { id },
                                None => trail::TrailReason::Clique { index: clique_idx },
                            };
                            match self.apply_literal(trail, neg, reason, clock) {
                                Ok(bounds::ApplyOutcome::Applied(n)) => {
                                    added = added.saturating_add(n)
                                }
                                Ok(bounds::ApplyOutcome::Conflict) => {
                                    return bounds::StepOutcome::clique_conflict(
                                        rec.support,
                                        clique_idx,
                                    );
                                }
                                Err(err) => return bounds::StepOutcome::Invariant(err),
                            }
                        }
                    }
                }
            }
        }

        bounds::StepOutcome::Ok(added)
    }

    /// Returns `true` when the watches of exactly-one clique `clique_idx` show that one more
    /// falsified member cannot propagate (a watch is true, or two distinct watches are open);
    /// `false` sends the caller to the full scan. Watches are re-verified hints, so rollback
    /// needs no undo, and a falsified watch is replaced by a cyclic scan after it.
    ///
    /// Moskewicz, Madigan, Zhao, Zhang and Malik (2001). Chaff: Engineering an Efficient SAT
    /// Solver. DAC.
    fn exactly_one_watches_open(
        &mut self,
        clique_idx: usize,
        members: &[structure::BinaryLiteral],
        clock: &mut clock::DetClock,
    ) -> bool {
        let len = members.len();
        if len < 2 {
            return false;
        }
        let state = |boxes: &[trail::ColBox], pos: usize| -> Option<bounds::WatchState> {
            let member = members.get(pos)?;
            let mbox = boxes.get(member.column.slot())?;
            let lit = member.to_trail_literal();
            Some(if lit.holds_in(*mbox) {
                bounds::WatchState::True
            } else if lit.falsified_by(*mbox) {
                bounds::WatchState::False
            } else {
                bounds::WatchState::Open
            })
        };
        let [w0, w1] = self
            .activities
            .clique_watches
            .get(clique_idx)
            .copied()
            .unwrap_or([0, 1]);
        let s0 = state(&self.sync.boxes_cache, w0);
        let s1 = state(&self.sync.boxes_cache, w1);
        clock.record(clock::CounterFamily::Propagation, 2);
        if s0 == Some(bounds::WatchState::True) || s1 == Some(bounds::WatchState::True) {
            return true;
        }
        let (bad, good) = match (s0, s1) {
            _ if w0 == w1 => return false,
            (Some(bounds::WatchState::Open), Some(bounds::WatchState::Open)) => return true,
            (Some(bounds::WatchState::False), Some(bounds::WatchState::Open)) => (w0, w1),
            (Some(bounds::WatchState::Open), Some(bounds::WatchState::False)) => (w1, w0),
            _ => return false,
        };
        let mut scanned = 0_u64;
        let mut replacement = None;
        for step in 1..len {
            let pos = bad.saturating_add(step) % len;
            if pos == good {
                continue;
            }
            scanned = scanned.saturating_add(1);
            if matches!(
                state(&self.sync.boxes_cache, pos),
                Some(bounds::WatchState::Open | bounds::WatchState::True)
            ) {
                replacement = Some(pos);
                break;
            }
        }
        clock.record(clock::CounterFamily::Propagation, scanned);
        match replacement {
            Some(pos) => {
                self.set_clique_watches(clique_idx, [pos, good]);
                true
            }
            None => false,
        }
    }

    /// Stores the watches of clique `clique_idx`, growing the table (charged as Scan).
    fn set_clique_watches(&mut self, clique_idx: usize, watches: [usize; 2]) {
        if clique_idx >= self.activities.clique_watches.len()
            && let Some(len) = clique_idx.checked_add(1)
        {
            let grown = len.saturating_sub(self.activities.clique_watches.len());
            self.activities.clique_watches.resize(len, [0, 1]);
            self.add_pending_scan(bounds::usize_ops(grown));
        }
        if let Some(slot) = self.activities.clique_watches.get_mut(clique_idx) {
            *slot = watches;
        }
    }
}
