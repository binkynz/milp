//! Binary implication and clique propagation rules with watched exactly-one cliques.

use milp_core::clock;
use milp_core::problem::{column, objective};
use milp_core::space::node as space_node;
use milp_core::util;

use super::super::bounds;
use crate::kernel::{structure, trail};

impl super::super::Propagation {
    pub(super) fn propagate_structure_col_impl(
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
                    util::sat_u64(rec.members.len()),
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
