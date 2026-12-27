//! Incremental objective-cutoff propagation over the cached objective activity state.

use milp_core::clock;
use milp_core::problem::column;
use milp_core::util;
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
                cache.level_slot == level_slot && cache.is_clean(cutoff, prune_ties)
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
                util::sat_u64(cache.terms.len().max(1)),
            );
            self.activities.objective_cache = Some(cache);
        }

        let Some(cache_ref) = self.activities.objective_cache.as_ref() else {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        };
        if cache_ref.coalesce_overflow || cache_ref.terms.is_empty() {
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        }
        if cache_ref.is_clean(cutoff, prune_ties) {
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
        let Some(candidates) = cache_ref.tightenable_terms(int_rhs, &self.sync.boxes_cache) else {
            clock.record(clock::CounterFamily::Propagation, 1);
            self.mark_objective_checked(cutoff, prune_ties);
            return super::super::PropagateOutcome::Consistent { applied: 0 };
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(candidates.len().max(1)),
        );

        let reason = trail::TrailReason::ObjectiveCutoff {
            level: level_spec.id,
        };
        match self.tighten_objective_terms(&candidates, (int_rhs, cont_rhs), reason, trail, clock) {
            Ok(applied) => {
                self.mark_objective_checked(cutoff, prune_ties);
                super::super::PropagateOutcome::Consistent { applied }
            }
            Err(stop) => stop,
        }
    }

    /// Tightens the objective terms at `candidates` against the integer and continuous right-hand
    /// sides, returning the literals applied or the outcome that stopped the walk.
    fn tighten_objective_terms(
        &mut self,
        candidates: &[usize],
        (int_rhs, cont_rhs): (i128, i128),
        reason: trail::TrailReason,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> Result<usize, super::super::PropagateOutcome> {
        let conflict = super::super::PropagateOutcome::Conflict {
            constraint: None,
            witness: None,
        };
        let mut applied = 0_usize;
        for &idx in candidates {
            if clock.is_frame_expired() {
                if let Some(cache) = self.activities.objective_cache.as_mut() {
                    cache.last_checked = None;
                    cache.obj_dirty = true;
                }
                return Err(super::super::PropagateOutcome::BudgetExpired { applied });
            }
            let Some(cache) = self.activities.objective_cache.as_ref() else {
                continue;
            };
            let Some(&term) = cache.terms.get(idx) else {
                continue;
            };
            let Some(&cbox) = self.sync.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let rhs = if cbox.integrality == column::Integrality::Integer {
                int_rhs
            } else {
                cont_rhs
            };
            let Some(lit) = bounds::derive_upper_cutoff_literal(term, cbox, cache.act, rhs) else {
                continue;
            };
            let n = match self.apply_literal(trail, lit, reason, clock) {
                Ok(bounds::ApplyOutcome::Applied(n)) => n,
                Ok(bounds::ApplyOutcome::Conflict) => return Err(conflict),
                Err(err) => return Err(super::super::PropagateOutcome::Invariant(err)),
            };
            applied = applied.saturating_add(n);
            if n > 0
                && let Some(act) = self.activities.objective_cache.as_ref().map(|c| c.act)
                && act.overflow_terms == 0
                && act.free_min == 0
                && act.min_finite > int_rhs
            {
                return Err(conflict);
            }
        }
        Ok(applied)
    }

    fn mark_objective_checked(&mut self, cutoff: &number::Rational, prune_ties: bool) {
        if let Some(cache) = self.activities.objective_cache.as_mut() {
            cache.last_checked = Some((cutoff.clone(), prune_ties));
            cache.obj_dirty = false;
        }
    }
}
