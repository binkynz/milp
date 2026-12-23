//! Root propagation snapshots and deterministic setup work accounting helpers.

use std::sync::Arc;

use milp_core::{clock, invariant, util};
use milp_model::kernel::{model, propagation, trail};

use crate::verify;

/// Immutable snapshot of a settled root [`propagation::Propagation`] and [`trail::Trail`] pair
/// shared across heuristic rules running on the same model and objective slot.
#[derive(Clone, Debug)]
pub struct RootPropagationSnapshot {
    trail: trail::Trail,
    prop: propagation::Propagation,
    active_slot: usize,
}

impl RootPropagationSnapshot {
    /// Wraps a consistently propagated root trail and propagator for `active_slot`.
    #[must_use]
    pub const fn new(
        trail: trail::Trail,
        prop: propagation::Propagation,
        active_slot: usize,
    ) -> Self {
        Self {
            trail,
            prop,
            active_slot,
        }
    }

    /// Honest element count copied when cloning both the propagator and trail.
    #[must_use]
    pub fn clone_ops(&self) -> u64 {
        self.prop
            .clone_ops()
            .saturating_add(self.trail.clone_ops())
            .max(1)
    }

    /// Borrows the settled root trail.
    #[must_use]
    pub const fn trail(&self) -> &trail::Trail {
        &self.trail
    }

    /// Borrows the settled root propagator.
    #[must_use]
    pub const fn prop(&self) -> &propagation::Propagation {
        &self.prop
    }

    /// Returns the objective slot this snapshot was propagated for.
    #[must_use]
    pub const fn active_slot(&self) -> usize {
        self.active_slot
    }

    /// Returns `true` when this snapshot targets the exact same `model::Model` allocation.
    #[must_use]
    pub fn matches_model(&self, km: &model::Model) -> bool {
        std::ptr::eq(self.prop.model().as_ref(), km)
    }

    /// Returns `true` when this snapshot targets `km` and `active_slot`.
    #[must_use]
    pub fn matches(&self, km: &model::Model, active_slot: usize) -> bool {
        self.active_slot == active_slot && self.matches_model(km)
    }
}

/// Effective setup operations for a propagator built either from `root_prop` or fresh.
#[must_use]
pub(crate) fn effective_prop_setup_ops(
    km: &model::Model,
    shared_model: Option<&Arc<model::Model>>,
    root_prop: Option<&Arc<RootPropagationSnapshot>>,
    local_boxes: Option<&[trail::ColBox]>,
    active_slot: usize,
) -> u64 {
    let fresh = propagation_setup_ops(km, shared_model, local_boxes);
    if local_boxes.is_none()
        && let Some(snap) = root_prop
        && snap.matches(km, active_slot)
    {
        return snap.clone_ops().min(fresh);
    }

    fresh
}

/// Clones a shared settled root propagation snapshot when no local boxes override the model,
/// charging its exact [`RootPropagationSnapshot::clone_ops`] cost as Scan work on `clock`.
#[must_use]
pub(crate) fn try_clone_root_propagation(
    root_prop: Option<&Arc<RootPropagationSnapshot>>,
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> Option<(propagation::Propagation, trail::Trail)> {
    if local_boxes.is_some() {
        return None;
    }
    let snap = root_prop?;
    if !snap.matches(km, active_slot) {
        return None;
    }
    let ops = snap.clone_ops();
    if !setup_fits_frame(clock, ops) {
        return None;
    }
    clock.record(clock::CounterFamily::Scan, ops);

    Some((snap.prop().clone(), snap.trail().clone()))
}

/// Initializes a [`trail::Trail`] from `km`, tightening bounds from `local_boxes`
/// when supplied (returning `Ok(None)` if local bounds cross, or `Err` on trail error).
pub(crate) fn trail_from_model_and_boxes(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
) -> Result<Option<trail::Trail>, invariant::Error> {
    let mut t = trail::Trail::from_model(km);
    if let Some(boxes) = local_boxes {
        for (spec, cbox) in km.columns().iter().zip(boxes.iter()) {
            if let Some(lo) = cbox.lower.finite()
                && !verify::propagate_literal_checked(
                    &mut t,
                    trail::Literal::lower(spec.id, lo),
                    trail::TrailReason::Decision,
                    &"verify::trail_from_model_and_boxes::lower",
                )?
            {
                return Ok(None);
            }
            if let Some(hi) = cbox.upper.finite()
                && !verify::propagate_literal_checked(
                    &mut t,
                    trail::Literal::upper(spec.id, hi),
                    trail::TrailReason::Decision,
                    &"verify::trail_from_model_and_boxes::upper",
                )?
            {
                return Ok(None);
            }
        }
    }

    Ok(Some(t))
}

/// Checks whether a fresh propagator and trail rebuild fits the active frame budget and, if so,
/// rebuilds both from `km` and `local_boxes` while charging their Scan work on `clock`.
/// Returns `Ok(None)` when the rebuild would exceed the frame budget or `local_boxes` cross.
pub(crate) fn rebuild_fresh_propagation(
    km: &model::Model,
    km_arc: &Arc<model::Model>,
    local_boxes: Option<&[trail::ColBox]>,
    clock: &mut clock::DetClock,
) -> Result<Option<(propagation::Propagation, trail::Trail)>, invariant::Error> {
    if !setup_fits_frame(clock, propagation_setup_ops(km, Some(km_arc), local_boxes)) {
        return Ok(None);
    }
    let Some(fresh_trail) = trail_from_model_and_boxes(km, local_boxes)? else {
        return Ok(None);
    };
    clock.record(clock::CounterFamily::Scan, trail_setup_ops(km, local_boxes));
    let fresh_prop = propagation::Propagation::new(Arc::clone(km_arc));
    clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());

    Ok(Some((fresh_prop, fresh_trail)))
}

/// Elements touched by `trail_from_model_and_boxes`: one per column for the dense
/// box/meta build in [`trail::Trail::from_model`], plus one per local-box side probed
/// through [`trail::Trail::propagate`]. Callers record it as Scan work right after the
/// build so the linear setup sweep is priced where it happens.
#[must_use]
pub fn trail_setup_ops(km: &model::Model, local_boxes: Option<&[trail::ColBox]>) -> u64 {
    let ncols = km.num_cols();
    let probed_sides = local_boxes.map_or(0, |boxes| boxes.len().min(ncols).saturating_mul(2));
    util::sat_u64(ncols.saturating_add(probed_sides))
}

/// Elements copied by a [`trail::Trail`] clone: the dense per-column box and metadata
/// tables plus every trail entry.
#[must_use]
pub(crate) fn trail_clone_ops(t: &trail::Trail) -> u64 {
    let elems = t
        .boxes()
        .len()
        .saturating_mul(2)
        .saturating_add(t.entries().len());
    util::sat_u64(elems)
}

/// Returns the shared kernel model when the caller supplied one, otherwise deep-clones `km`
/// and charges the copy ([`model_clone_ops`]) as Scan work on `clock`.
pub(crate) fn shared_or_cloned_model(
    km: &model::Model,
    shared: Option<&Arc<model::Model>>,
    clock: &mut clock::DetClock,
) -> Arc<model::Model> {
    if let Some(shared) = shared {
        return Arc::clone(shared);
    }
    clock.record(clock::CounterFamily::Scan, model_clone_ops(km));

    Arc::new(km.clone())
}

/// Scan elements of the fixed setup a propagation-based rule pays before its first frame
/// check: the model copy when no shared model is available ([`model_clone_ops`]), the root
/// propagator build ([`propagation::Propagation::setup_ops_for`]), and the root trail build
/// ([`trail_setup_ops`]). Computed from model sizes alone, before any of it is built.
#[must_use]
pub(crate) fn propagation_setup_ops(
    km: &model::Model,
    shared: Option<&Arc<model::Model>>,
    local_boxes: Option<&[trail::ColBox]>,
) -> u64 {
    propagator_setup_ops(km, shared).saturating_add(trail_setup_ops(km, local_boxes))
}

/// Scan elements of the model copy (when no shared model is available) plus the root
/// propagator build, for rules whose trail is already built.
#[must_use]
pub(crate) fn propagator_setup_ops(km: &model::Model, shared: Option<&Arc<model::Model>>) -> u64 {
    let clone_ops = if shared.is_some() {
        0
    } else {
        model_clone_ops(km)
    };

    clone_ops.saturating_add(propagation::Propagation::setup_ops_for(km))
}

/// Sub-tick cap of the initial propagation a fixing rule runs on its base trail, priced as
/// Propagation work with the clock's own weights so the cap scales with the model and with
/// the propagation price.
///
/// One root sweep (`rows + cols + 2 * nnz` operations: every queued row and column dequeued,
/// every row term scanned, every incident activity updated once) is a lower bound only:
/// reaching the fixpoint requeues every row whose activity a tightening changed, and replaying
/// local boxes first applies every local bound change and propagates its consequences. Both
/// are bounded by the work of one fixing pass
/// ([`propagation::Propagation::fixing_pass_ops_for`]), in which every nonzero is updated,
/// requeued, dequeued, and rescanned a bounded number of times.
#[must_use]
pub(crate) fn initial_propagation_cap_sub_ticks(clock: &clock::DetClock, km: &model::Model) -> u64 {
    clock
        .weights()
        .charge_for(
            clock::CounterFamily::Propagation,
            propagation::Propagation::fixing_pass_ops_for(km),
        )
        .max(1)
}

/// Returns `true` when a fixed setup of `scan_ops` Scan elements, priced with the clock's own
/// weights, finishes strictly inside the active frame budget
/// ([`clock::DetClock::frame_budget_remaining_sub_ticks`]); always `true` outside any budget
/// frame.
///
/// A rule checks this before paying an `O(nnz)` setup so it declines (charging nothing)
/// instead of overshooting its deadline by the whole setup cost. The frame budget is
/// deterministic work and never reflects the global work limit, so declining is identical
/// under any limit.
#[must_use]
pub(crate) fn setup_fits_frame(clock: &clock::DetClock, scan_ops: u64) -> bool {
    clock.frame_budget_remaining_sub_ticks().is_none_or(|rem| {
        clock
            .weights()
            .charge_for(clock::CounterFamily::Scan, scan_ops)
            < rem
    })
}

/// Elements copied by a deep `model::Model` clone: every column spec, every linear row
/// descriptor, and every stored nonzero (linear, indicator, and cardinality terms).
#[must_use]
pub(crate) fn model_clone_ops(km: &model::Model) -> u64 {
    let elems = km
        .num_cols()
        .saturating_add(km.num_linear())
        .saturating_add(km.num_indicators())
        .saturating_add(km.num_cardinalities())
        .saturating_add(km.total_nnz());
    util::sat_u64(elems)
}

/// Elements touched by [`verify::objective_coeffs_f64_at`] / [`verify::objective_coeffs_i64_at`]:
/// the dense `ncols` fill plus one scatter per objective term of `level_slot`.
#[must_use]
pub fn objective_coeffs_ops(km: &model::Model, level_slot: usize) -> u64 {
    milp_model::kernel::dive::objective_coeffs_ops(km, level_slot)
}
