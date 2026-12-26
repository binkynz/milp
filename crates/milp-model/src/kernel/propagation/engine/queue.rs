//! Fixpoint propagation driver and dirty-queue draining.

use milp_core::clock;
use milp_core::problem::{column, objective};
use milp_core::space::node as space_node;

use super::super::bounds;
use crate::kernel::{structure, trail};

/// Queue entry being propagated, by family and slot.
#[derive(Clone, Copy)]
enum Dirty {
    Linear(usize),
    Indicator(usize),
    Cardinality(usize),
    Structure(usize),
}

impl super::super::Propagation {
    /// Runs sparse fixpoint propagation over linear rows, native indicators,
    /// native cardinalities, cliques, and binary implications metered on `clock`.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> super::super::PropagateOutcome {
        self.sync_from_trail(trail);
        debug_assert_eq!(self.sync.synced_trail_len, trail.len());
        let outcome = self.drain_queues(trail, st, level, lineage, clock);
        self.record_pending_work(clock);

        outcome
    }

    /// Dequeues dirty rows, indicators, cardinalities, and structure columns until fixpoint,
    /// conflict, or frame expiry. Each dequeue is one Propagation op (the queue pop plus the
    /// residual test that decides whether the entry needs a term scan), recorded at the top of
    /// the next iteration so frame expiry sees it.
    fn drain_queues(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> super::super::PropagateOutcome {
        let mut applied = 0_usize;

        while !self.queues.linear_queue.is_empty()
            || !self.queues.ind_queue.is_empty()
            || !self.queues.card_queue.is_empty()
            || !self.queues.col_struct_queue.is_empty()
        {
            self.record_pending_work(clock);
            if clock.is_frame_expired() {
                return super::super::PropagateOutcome::BudgetExpired { applied };
            }
            self.add_pending_propagation(1);

            let (step, dirty) = if let Some(slot) = self.queues.linear_queue.pop_first() {
                let step = self.propagate_linear_row(slot, trail, clock);
                (step, Dirty::Linear(slot))
            } else if let Some(slot) = self.queues.ind_queue.pop_first() {
                let step = self.propagate_indicator(slot, trail, clock);
                (step, Dirty::Indicator(slot))
            } else if let Some(slot) = self.queues.card_queue.pop_first() {
                let step = self.propagate_cardinality(slot, trail, clock);
                (step, Dirty::Cardinality(slot))
            } else if let Some(col) = self.pop_structured_col(st) {
                let step = self.propagate_structure_col(col, trail, st, level, lineage, clock);
                (step, Dirty::Structure(col.slot()))
            } else {
                continue;
            };
            match step {
                bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                bounds::StepOutcome::BudgetExpired(added) => {
                    self.requeue(dirty);
                    return super::super::PropagateOutcome::BudgetExpired {
                        applied: applied.saturating_add(added),
                    };
                }
                bounds::StepOutcome::Conflict {
                    constraint,
                    witness,
                } => {
                    return super::super::PropagateOutcome::Conflict {
                        constraint,
                        witness,
                    };
                }
                bounds::StepOutcome::Invariant(err) => {
                    return super::super::PropagateOutcome::Invariant(err);
                }
            }
        }

        super::super::PropagateOutcome::Consistent { applied }
    }

    /// Dequeues the next column with an implication or clique, dropping the queued columns before
    /// it that have neither (one Scan op each).
    fn pop_structured_col(&mut self, st: &structure::Structure) -> Option<column::Id> {
        let mut dropped = 0_usize;
        let mut found = None;
        while let Some(slot) = self.queues.col_struct_queue.pop_first() {
            if let Ok(col) = u32::try_from(slot).map(column::Id::new)
                && !(st.implications.edges_of(col).is_empty()
                    && st.cliques.cliques_of(col).is_empty())
            {
                found = Some(col);
                break;
            }
            dropped = dropped.saturating_add(1);
        }
        self.add_pending_scan(bounds::usize_ops(dropped));

        found
    }

    fn requeue(&mut self, dirty: Dirty) {
        match dirty {
            Dirty::Linear(slot) => self.queues.linear_queue.insert(slot),
            Dirty::Indicator(slot) => self.queues.ind_queue.insert(slot),
            Dirty::Cardinality(slot) => self.queues.card_queue.insert(slot),
            Dirty::Structure(slot) => self.queues.col_struct_queue.insert(slot),
        }
    }
}
