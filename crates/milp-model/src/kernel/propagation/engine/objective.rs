//! Incremental objective-cutoff propagation over the cached objective activity state.

use std::cmp::Reverse;

use milp_core::clock;
use milp_core::problem::column;
use milp_exact::number;

use super::super::bounds;
use super::super::state;
use crate::kernel::trail;

impl super::super::Propagation {
    /// Returns `true` when the cached objective cutoff state for `level_slot` is already at a
    /// clean fixpoint for `(cutoff, prune_ties)` with no objective column tightenings pending.
    #[must_use]
    pub fn is_objective_cutoff_clean(
        &self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
    ) -> bool {
        self.activities
            .objective_cache
            .as_ref()
            .is_some_and(|cache| {
                cache.level_slot == level_slot
                    && !cache.obj_dirty
                    && cache
                        .last_checked
                        .as_ref()
                        .is_some_and(|(prev_cut, prev_ties)| {
                            prev_cut == cutoff && *prev_ties == prune_ties
                        })
            })
    }

    /// Propagates an active-level objective cutoff bound (`c^T x + offset <= cutoff`, or
    /// `< cutoff` when `prune_ties` is true) over `trail`, using an incrementally maintained
    /// objective [`super::super::activity::RowActivity`] cache so no-op checks complete in `O(1)`.
    pub fn propagate_objective_cutoff(
        &mut self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> super::super::PropagateOutcome {
        self.sync_from_trail(trail);
        self.record_pending_work(clock);
        if clock.is_frame_expired() {
            return super::super::PropagateOutcome::BudgetExpired { applied: 0 };
        }
        let Some(level_spec) = self.model.levels().get(level_slot).copied() else {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        };
        let Some((int_rhs, cont_rhs)) =
            bounds::cutoff_activity_limits(cutoff, level_spec.offset, prune_ties)
        else {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        };

        let needs_rebuild = self
            .activities
            .objective_cache
            .as_ref()
            .is_none_or(|c| c.level_slot != level_slot);
        if needs_rebuild {
            let cache =
                state::ObjectiveCutoffCache::build(&self.model, level_slot, &self.sync.boxes_cache);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(cache.terms.len().max(1)).unwrap_or(u64::MAX),
            );
            self.activities.objective_cache = Some(cache);
        }

        let Some(cache_ref) = self.activities.objective_cache.as_ref() else {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        };
        if cache_ref.coalesce_overflow || cache_ref.terms.is_empty() {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        }
        if !cache_ref.obj_dirty
            && cache_ref
                .last_checked
                .as_ref()
                .is_some_and(|(prev_cut, prev_ties)| prev_cut == cutoff && *prev_ties == prune_ties)
        {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        }

        let act = cache_ref.act;
        if act.overflow_terms > 0 {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        }
        if act.free_min == 0 && act.min_finite > int_rhs {
            clock.record(clock::CounterFamily::Propagation, 1);
            return super::super::PropagateOutcome::Conflict {
                constraint: None,
                witness: None,
            };
        }
        let gap_opt = int_rhs.checked_sub(act.min_finite);
        let top_entry = cache_ref.active_spreads.first().copied();
        let no_tightenable = act.free_min > 1
            || (act.free_max == 0 && act.max_finite <= int_rhs)
            || (act.free_min == 0
                && match top_entry {
                    None => true,
                    Some((Some(Reverse(top_sp)), _)) => gap_opt.is_none_or(|gap| gap >= top_sp),
                    Some((None, _)) => false,
                });
        if no_tightenable {
            clock.record(clock::CounterFamily::Propagation, 1);
            if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
                cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
                cache_mut.obj_dirty = false;
            }
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        }

        let mut candidates = Vec::new();
        for &(sp_opt, term_idx) in &cache_ref.active_spreads {
            let matches = if act.free_min == 1 {
                sp_opt.is_none()
            } else {
                match sp_opt {
                    None => true,
                    Some(Reverse(sp)) => gap_opt.is_some_and(|gap| sp > gap),
                }
            };
            if !matches {
                break;
            }
            candidates.push(usize::try_from(term_idx).unwrap_or(usize::MAX));
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(candidates.len().max(1)).unwrap_or(u64::MAX),
        );

        let mut applied = 0_usize;
        for idx in candidates {
            if clock.is_frame_expired() {
                if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
                    cache_mut.last_checked = None;
                    cache_mut.obj_dirty = true;
                }
                return super::super::PropagateOutcome::BudgetExpired { applied };
            }
            let Some(&term) = self
                .activities
                .objective_cache
                .as_ref()
                .and_then(|c| c.terms.get(idx))
            else {
                continue;
            };
            let Some(&cbox) = self.sync.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(cur_act) = self.activities.objective_cache.as_ref().map(|c| c.act) else {
                continue;
            };
            let rhs = if cbox.integrality == column::Integrality::Integer {
                int_rhs
            } else {
                cont_rhs
            };
            let Some(lit) = bounds::derive_upper_cutoff_literal(term, cbox, cur_act, rhs) else {
                continue;
            };

            match self.apply_literal(
                trail,
                lit,
                trail::TrailReason::ObjectiveCutoff {
                    level: level_spec.id,
                },
                clock,
            ) {
                Ok(bounds::ApplyOutcome::Applied(n)) => {
                    if n > 0 {
                        applied = applied.saturating_add(n);
                        if let Some(next_act) =
                            self.activities.objective_cache.as_ref().map(|c| c.act)
                            && next_act.overflow_terms == 0
                            && next_act.free_min == 0
                            && next_act.min_finite > int_rhs
                        {
                            return super::super::PropagateOutcome::Conflict {
                                constraint: None,
                                witness: None,
                            };
                        }
                    }
                }
                Ok(bounds::ApplyOutcome::Conflict) => {
                    return super::super::PropagateOutcome::Conflict {
                        constraint: None,
                        witness: None,
                    };
                }
                Err(err) => {
                    return super::super::PropagateOutcome::Invariant(err);
                }
            }
        }

        if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
            cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
            cache_mut.obj_dirty = false;
        }

        super::super::PropagateOutcome::Consistent { applied }
    }
}
