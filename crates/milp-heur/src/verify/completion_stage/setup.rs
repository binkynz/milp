//! Root propagation snapshots and deterministic setup work accounting helpers.

use std::sync::Arc;

use milp_core::{clock, invariant, problem, util};
use milp_model::kernel::{model, propagation, structure, trail};

use crate::{adapter_budget, verify};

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
fn try_clone_root_propagation(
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
fn rebuild_fresh_propagation(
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

/// How [`base_propagation`] runs the first propagation of a freshly built base trail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FirstRun {
    /// Leave the starting boxes unpropagated.
    Skip,
    /// Run on the caller's frame and give up when that expires.
    ToFrameEnd,
    /// Run for at most this many sub-ticks; on expiry start over from an unpropagated base.
    Capped(u64),
    /// Like [`Self::Capped`], but on expiry keep the propagator and reset only the trail.
    CappedKeepPropagator(u64),
    /// Like [`Self::Capped`], also ending once the clock has spent `end_sub_ticks` in total. The
    /// trail is charged even when the propagator then does not fit.
    CappedUntil {
        cap_sub_ticks: u64,
        end_sub_ticks: u64,
    },
}

/// Inputs of [`base_propagation`].
pub(crate) struct BaseRequest<'a> {
    pub(crate) km: &'a model::Model,
    pub(crate) st: &'a structure::Structure,
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) active_slot: usize,
    /// Starting trail when the caller already built (and charged) one.
    pub(crate) built_trail: Option<trail::Trail>,
    pub(crate) first_run: FirstRun,
}

/// Propagator and trail a propagation-based rule starts from.
pub(crate) struct Base {
    pub(crate) prop: propagation::Propagation,
    pub(crate) trail: trail::Trail,
    /// Whether the trail reached its propagation fixpoint.
    pub(crate) settled: bool,
    /// Work spent on the first propagation run.
    pub(crate) first_run_sub_ticks: u64,
}

/// Outcome of [`base_propagation`].
pub(crate) enum BaseState {
    /// The rule can start.
    Ready(Box<Base>),
    /// The starting boxes cross or propagate to a conflict.
    Infeasible,
    /// The setup does not fit the active frame.
    NoBudget,
}

impl BaseState {
    /// The base, `Complete(None)` when the boxes admit no point, or a run cut short.
    pub(crate) fn into_budgeted(
        self,
        cancel: Option<&clock::CancelToken>,
    ) -> clock::Budgeted<Option<Box<Base>>> {
        match self {
            Self::Ready(base) => clock::Budgeted::Complete(Some(base)),
            Self::Infeasible => clock::Budgeted::Complete(None),
            Self::NoBudget => adapter_budget::cut_short(cancel, None),
        }
    }
}

/// Runs the first propagation within the cap `first_run` allows; `None` when no work is left.
fn run_first_propagation(
    prop: &mut propagation::Propagation,
    trail: &mut trail::Trail,
    st: &structure::Structure,
    level_id: problem::objective::LevelId,
    first_run: FirstRun,
    clock: &mut clock::DetClock,
) -> Option<propagation::PropagateOutcome> {
    let cap = match first_run {
        FirstRun::Skip | FirstRun::ToFrameEnd => {
            return Some(prop.propagate(trail, st, level_id, None, clock));
        }
        FirstRun::Capped(cap) | FirstRun::CappedKeepPropagator(cap) => cap,
        FirstRun::CappedUntil {
            cap_sub_ticks,
            end_sub_ticks,
        } => {
            let left = end_sub_ticks.saturating_sub(clock.spent_sub_ticks());
            if left == 0 || clock.is_frame_expired() {
                return None;
            }
            cap_sub_ticks.min(left).max(1)
        }
    };
    let mut frame = clock.push_frame_sub_ticks(cap);
    let outcome = prop.propagate(trail, st, level_id, None, frame.clock_mut());
    let _ = frame.finish();

    Some(outcome)
}

/// Identifier of the objective level in `active_slot`, or level 0 when the slot is empty.
#[must_use]
pub(crate) fn objective_level_id(
    km: &model::Model,
    active_slot: usize,
) -> problem::objective::LevelId {
    km.levels()
        .get(active_slot)
        .map_or(problem::objective::LevelId::new(0), |level| level.id)
}

/// Builds the propagator and trail a rule starts from: a copy of the settled root snapshot when it
/// applies, otherwise a fresh pair propagated as [`BaseRequest::first_run`] asks. All setup work is
/// charged to `clock`; a setup that cannot fit the active frame is declined before it is built.
pub(crate) fn base_propagation(
    req: BaseRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<BaseState, invariant::Error> {
    let BaseRequest {
        km,
        st,
        shared_model,
        root_prop,
        local_boxes,
        active_slot,
        built_trail,
        first_run,
    } = req;
    if let Some((prop, trail)) =
        try_clone_root_propagation(root_prop, km, local_boxes, active_slot, clock)
    {
        return Ok(BaseState::Ready(Box::new(Base {
            prop,
            trail,
            settled: true,
            first_run_sub_ticks: 0,
        })));
    }

    let trail_ops = if built_trail.is_some() {
        0
    } else {
        trail_setup_ops(km, local_boxes)
    };
    let setup_ops = propagator_setup_ops(km, shared_model).saturating_add(trail_ops);
    if !setup_fits_frame(clock, setup_ops) {
        if matches!(first_run, FirstRun::CappedUntil { .. }) {
            clock.record(clock::CounterFamily::Scan, trail_ops);
        }
        return Ok(BaseState::NoBudget);
    }
    let starting_trail = match built_trail {
        Some(built) => Some(built),
        None => trail_from_model_and_boxes(km, local_boxes)?,
    };
    let Some(mut trail) = starting_trail else {
        return Ok(BaseState::Infeasible);
    };
    clock.record(clock::CounterFamily::Scan, trail_ops);
    let km_arc = shared_or_cloned_model(km, shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());

    if first_run == FirstRun::Skip {
        return Ok(BaseState::Ready(Box::new(Base {
            prop,
            trail,
            settled: false,
            first_run_sub_ticks: 0,
        })));
    }
    let started = clock.spent_sub_ticks();
    let level_id = objective_level_id(km, active_slot);
    let Some(outcome) =
        run_first_propagation(&mut prop, &mut trail, st, level_id, first_run, clock)
    else {
        return Ok(BaseState::NoBudget);
    };
    let first_run_sub_ticks = clock.spent_sub_ticks().saturating_sub(started);
    let settled = match outcome {
        propagation::PropagateOutcome::Consistent { .. } => true,
        propagation::PropagateOutcome::Conflict { .. } => return Ok(BaseState::Infeasible),
        propagation::PropagateOutcome::Invariant(err) => return Err(err),
        propagation::PropagateOutcome::BudgetExpired { .. } => false,
    };
    if !settled {
        match first_run {
            FirstRun::Skip | FirstRun::ToFrameEnd => return Ok(BaseState::NoBudget),
            FirstRun::Capped(_) | FirstRun::CappedUntil { .. } => {
                let Some(rebuilt) = rebuild_fresh_propagation(km, &km_arc, local_boxes, clock)?
                else {
                    return Ok(BaseState::NoBudget);
                };
                (prop, trail) = rebuilt;
            }
            FirstRun::CappedKeepPropagator(_) => {
                let Some(reset) = trail_from_model_and_boxes(km, local_boxes)? else {
                    return Ok(BaseState::Infeasible);
                };
                clock.record(clock::CounterFamily::Scan, trail_setup_ops(km, local_boxes));
                trail = reset;
                prop.sync_root_boxes_idle(&trail);
                prop.record_pending_work(clock);
            }
        }
    }

    Ok(BaseState::Ready(Box::new(Base {
        prop,
        trail,
        settled,
        first_run_sub_ticks,
    })))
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, structure, trail};

    /// A chain that fixes every binary once the last row forces the first one.
    fn chain() -> (Arc<model::Model>, structure::Structure) {
        let mut b = problem::builder::Builder::new();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let xs: Vec<_> = (0..32).map(|_| b.add_binary().expect("x")).collect();
        for pair in xs.windows(2) {
            if let [x, y] = *pair {
                b.add_linear_domain(vec![(y, 1), (x, -1)], domain::Range::AtLeast(0), origin)
                    .expect("link");
            }
        }
        let first = xs.first().copied().expect("first");
        let last = xs.last().copied().expect("last");
        b.add_linear_domain(
            vec![(first, 2), (last, 1)],
            domain::Range::AtLeast(2),
            origin,
        )
        .expect("force");
        let km = model::Model::from_problem(&b.build().expect("problem")).expect("model");
        let st = structure::Structure::extract_from_model(&km, &mut test_clock());

        (Arc::new(km), st)
    }

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    fn request<'a>(
        km: &'a Arc<model::Model>,
        st: &'a structure::Structure,
        first_run: super::FirstRun,
    ) -> super::BaseRequest<'a> {
        super::BaseRequest {
            km,
            st,
            shared_model: Some(km),
            root_prop: None,
            local_boxes: None,
            active_slot: 0,
            built_trail: None,
            first_run,
        }
    }

    fn ready(state: super::BaseState) -> super::Base {
        match state {
            super::BaseState::Ready(base) => *base,
            super::BaseState::Infeasible => panic!("infeasible"),
            super::BaseState::NoBudget => panic!("no budget"),
        }
    }

    #[test]
    fn every_uncut_first_run_reaches_the_boxes_of_the_shared_snapshot() {
        let (km, st) = chain();
        let mut clk = test_clock();
        let full = ready(
            super::base_propagation(request(&km, &st, super::FirstRun::ToFrameEnd), &mut clk)
                .expect("base"),
        );
        let fresh_work = clk.spent_sub_ticks();
        assert!(full.settled && full.first_run_sub_ticks > 0);
        assert!(
            full.trail
                .boxes()
                .iter()
                .all(|b| b.fixed_value() == Some(1))
        );

        for first_run in [
            super::FirstRun::Capped(u64::MAX / 4),
            super::FirstRun::CappedKeepPropagator(u64::MAX / 4),
            super::FirstRun::CappedUntil {
                cap_sub_ticks: u64::MAX / 4,
                end_sub_ticks: u64::MAX / 4,
            },
        ] {
            let mut clk = test_clock();
            let base = ready(
                super::base_propagation(request(&km, &st, first_run), &mut clk).expect("base"),
            );
            assert!(base.settled);
            assert_eq!(base.trail.boxes(), full.trail.boxes());
            assert_eq!(clk.spent_sub_ticks(), fresh_work);
        }

        let boxes = full.trail.boxes().to_vec();
        let snapshot = Arc::new(super::RootPropagationSnapshot::new(
            full.trail, full.prop, 0,
        ));
        let mut clk = test_clock();
        let mut req = request(&km, &st, super::FirstRun::ToFrameEnd);
        req.root_prop = Some(&snapshot);
        let shared = ready(super::base_propagation(req, &mut clk).expect("base"));
        assert!(shared.settled);
        assert_eq!(shared.trail.boxes(), boxes);
        assert!(clk.spent_sub_ticks() < fresh_work);
    }

    #[test]
    fn a_cut_first_run_starts_over_or_gives_up_as_asked() {
        let (km, st) = chain();
        let start = trail::Trail::from_model(&km);
        for first_run in [
            super::FirstRun::Skip,
            super::FirstRun::Capped(1),
            super::FirstRun::CappedKeepPropagator(1),
        ] {
            let base = ready(
                super::base_propagation(request(&km, &st, first_run), &mut test_clock())
                    .expect("base"),
            );
            assert!(!base.settled);
            assert_eq!(base.trail.boxes(), start.boxes());
        }
        let ended = super::FirstRun::CappedUntil {
            cap_sub_ticks: 1,
            end_sub_ticks: 0,
        };
        assert!(matches!(
            super::base_propagation(request(&km, &st, ended), &mut test_clock()).expect("base"),
            super::BaseState::NoBudget
        ));
    }

    #[test]
    fn crossing_boxes_are_infeasible_and_a_misfit_setup_is_free() {
        let (km, st) = chain();
        let mut boxes = trail::Trail::from_model(&km).boxes().to_vec();
        if let Some(first) = boxes.first_mut() {
            first.lower = domain::Endpoint::Finite(2);
        }
        let mut req = request(&km, &st, super::FirstRun::ToFrameEnd);
        req.local_boxes = Some(&boxes);
        assert!(matches!(
            super::base_propagation(req, &mut test_clock()).expect("base"),
            super::BaseState::Infeasible
        ));

        let mut clk = test_clock();
        let mut frame = clk.push_frame_sub_ticks(1);
        assert!(matches!(
            super::base_propagation(
                request(&km, &st, super::FirstRun::Capped(u64::MAX / 4)),
                frame.clock_mut()
            )
            .expect("base"),
            super::BaseState::NoBudget
        ));
        assert_eq!(frame.finish(), 0);
    }
}
