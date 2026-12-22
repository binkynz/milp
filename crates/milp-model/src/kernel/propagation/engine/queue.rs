//! Fixpoint propagation driver and dirty-queue draining.

use milp_core::clock;
use milp_core::problem::{column, objective};
use milp_core::space::node as space_node;

use super::super::bounds;
use crate::kernel::{structure, trail};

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

            if let Some(row_slot) = self.queues.linear_queue.pop_first() {
                match self.propagate_linear_row(row_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.linear_queue.insert(row_slot);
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
                continue;
            }

            if let Some(ind_slot) = self.queues.ind_queue.pop_first() {
                match self.propagate_indicator(ind_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.ind_queue.insert(ind_slot);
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
                continue;
            }

            if let Some(card_slot) = self.queues.card_queue.pop_first() {
                match self.propagate_cardinality(card_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.card_queue.insert(card_slot);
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
                continue;
            }

            if let Some(col_slot) = self.queues.col_struct_queue.pop_first()
                && let Ok(slot_u32) = u32::try_from(col_slot)
            {
                let col = column::Id::new(slot_u32);
                match self.propagate_structure_col(col, trail, st, level, lineage, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.col_struct_queue.insert(col_slot);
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
        }

        super::super::PropagateOutcome::Consistent { applied }
    }
}
