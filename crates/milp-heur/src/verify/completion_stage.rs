//! Pending integer skeleton staging, setup work accounting, and budgeted LP completion.

mod working;

use std::sync::Arc;

use num_traits::Zero as _;

use milp_core::{clock, invariant, problem};
use milp_model::kernel::{model, propagation, trail};
use milp_model::lp_bridge::{completion, session};
use milp_model::policy;

use super::check;
use super::objective;
use crate as heur;

pub(super) fn completion_budgets(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    work_cap_override_sub: Option<u64>,
) -> (clock::QuantizedCap, u32) {
    let default_work_cap = || {
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
        let work_wu = nnz.saturating_mul(64).max(16_384);
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(work_wu))
    };
    let work_cap = work_cap_override_sub
        .map_or_else(default_work_cap, clock::QuantizedCap::from_sub_ticks)
        .min(lp_policy.node_work_cap.as_cap());
    let pivot_cap = u32::try_from(
        km.num_cols()
            .saturating_add(km.num_linear())
            .saturating_mul(16)
            .max(512),
    )
    .unwrap_or(u32::MAX)
    .min(lp_policy.max_node_pivots.get());

    (work_cap, pivot_cap)
}

/// Pure-integer-feasible coordinate skeleton awaiting continuous LP completion
/// inside a decoupled sibling clock frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingSkeleton {
    pub(crate) values: Vec<i64>,
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) active_slot: usize,
}

/// Outcome returned by heuristic runners supporting deferred continuous completion.
#[derive(Clone, Debug)]
pub(crate) enum RuleOutcome {
    Candidate(heur::PrimalCandidate),
    PendingSkeletons(Vec<PendingSkeleton>),
    None,
}

/// Target metadata and deferral switch for [`complete_or_defer_i64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletionTarget {
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) work_cap_override_sub_ticks: Option<u64>,
}

impl CompletionTarget {
    #[must_use]
    pub(crate) const fn new(
        source: heur::CandidateSource,
        rule: Option<heur::RuleFamily>,
        defer_completion: bool,
        active_slot: usize,
    ) -> Self {
        Self {
            source,
            rule,
            defer_completion,
            active_slot,
            work_cap_override_sub_ticks: None,
        }
    }

    #[must_use]
    pub(crate) const fn with_work_cap_sub_ticks(mut self, cap_sub_ticks: Option<u64>) -> Self {
        self.work_cap_override_sub_ticks = cap_sub_ticks;
        self
    }
}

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
                && !super::propagate_literal_checked(
                    &mut t,
                    trail::Literal::lower(spec.id, lo),
                    trail::TrailReason::Decision,
                    &"verify::trail_from_model_and_boxes::lower",
                )?
            {
                return Ok(None);
            }
            if let Some(hi) = cbox.upper.finite()
                && !super::propagate_literal_checked(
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

/// Elements touched by `trail_from_model_and_boxes`: one per column for the dense
/// box/meta build in [`trail::Trail::from_model`], plus one per local-box side probed
/// through [`trail::Trail::propagate`]. Callers record it as Scan work right after the
/// build so the linear setup sweep is priced where it happens.
#[must_use]
pub fn trail_setup_ops(km: &model::Model, local_boxes: Option<&[trail::ColBox]>) -> u64 {
    let ncols = km.num_cols();
    let probed_sides = local_boxes.map_or(0, |boxes| boxes.len().min(ncols).saturating_mul(2));
    u64::try_from(ncols.saturating_add(probed_sides)).unwrap_or(u64::MAX)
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
    u64::try_from(elems).unwrap_or(u64::MAX)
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
    u64::try_from(elems).unwrap_or(u64::MAX)
}

/// Elements touched by [`super::objective_coeffs_f64_at`] / [`super::objective_coeffs_i64_at`]: the
/// dense `ncols` fill plus one scatter per objective term of `level_slot`.
#[must_use]
pub fn objective_coeffs_ops(km: &model::Model, level_slot: usize) -> u64 {
    milp_model::kernel::dive::objective_coeffs_ops(km, level_slot)
}

pub(crate) fn push_unique_skeleton(
    skeletons: &mut Vec<PendingSkeleton>,
    cand: PendingSkeleton,
    clock: &mut clock::DetClock,
) {
    let cmp_ops = skeletons.len().saturating_mul(cand.values.len().max(1));
    if cmp_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(cmp_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if !skeletons
        .iter()
        .any(|existing| existing.values == cand.values)
    {
        skeletons.push(cand);
    }
}

pub(crate) fn rank_skeletons_by_int_obj(
    km: &model::Model,
    active_slot: usize,
    skeletons: &mut [PendingSkeleton],
    clock: &mut clock::DetClock,
) {
    if skeletons.len() <= 1 || active_slot >= km.levels().len() {
        return;
    }
    let cols = km.columns();
    let terms = km.level_terms(active_slot);
    let rank_ops = skeletons.len().saturating_mul(terms.len().max(1));
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(rank_ops.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut keyed: Vec<(num_bigint::BigInt, usize, PendingSkeleton)> = skeletons
        .iter()
        .cloned()
        .enumerate()
        .map(|(idx, skel)| {
            let mut int_obj = num_bigint::BigInt::zero();
            for term in terms {
                let c_slot = term.column.slot();
                if cols
                    .get(c_slot)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                    && let Some(&v) = skel.values.get(c_slot)
                    && v != 0
                    && term.coeff != 0
                {
                    int_obj += num_bigint::BigInt::from(term.coeff) * num_bigint::BigInt::from(v);
                }
            }
            (int_obj, idx, skel)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (dst, (_, _, skel)) in skeletons.iter_mut().zip(keyed) {
        *dst = skel;
    }
}

/// Attempts completion on `current_vals`, falling back to `best_partial` when present and
/// distinct from `current_vals`.
pub(crate) fn complete_current_or_partial_i64(
    km: &model::Model,
    current_vals: &[i64],
    best_partial: Option<&[i64]>,
    lp_policy: &policy::LpBridgePolicy,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    let first = complete_or_defer_i64(km, current_vals, lp_policy, target, cancel, clock)?;
    if !matches!(first, RuleOutcome::None) {
        return Ok(first);
    }
    if let Some(partial_vals) = best_partial
        && partial_vals != current_vals
    {
        return complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock);
    }

    Ok(RuleOutcome::None)
}

pub(crate) fn complete_or_defer_i64(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(RuleOutcome::None);
    }
    if !check::pure_integer_rows_satisfied(km, vals, clock) {
        return Ok(RuleOutcome::None);
    }
    if !objective::has_continuous_columns(km) {
        return Ok(
            match check::verify_integer_values_at(
                km,
                vals,
                target.active_slot,
                target.source,
                target.rule,
                clock,
            )? {
                Some(cand) => RuleOutcome::Candidate(cand),
                None => RuleOutcome::None,
            },
        );
    }
    if target.defer_completion {
        return Ok(RuleOutcome::PendingSkeletons(vec![PendingSkeleton {
            values: vals.to_vec(),
            source: target.source,
            rule: target.rule,
            active_slot: target.active_slot,
        }]));
    }

    Ok(
        match super::complete_and_verify_target(km, vals, lp_policy, target, cancel, clock)? {
            Some(cand) => RuleOutcome::Candidate(cand),
            None => RuleOutcome::None,
        },
    )
}

/// Inputs of one skeleton completion attempt.
pub(crate) struct SkeletonCompletionCtx<'a> {
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
    /// Caller's working LP, re-solved warm when present.
    pub(crate) live_lp: Option<&'a mut session::LpSession>,
    /// Basis an earlier expired attempt on this skeleton reached.
    pub(crate) warm: Option<&'a super::CompletionBasis>,
    pub(crate) work_cap: clock::QuantizedCap,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Work a [`complete_pending_skeleton`] attempt spends outside its re-solve, priced before it
/// starts: the fixing scans, and on `live_lp` the hold, a warm basis load and the restore.
pub(crate) fn completion_overhead_sub_ticks(
    km: &model::Model,
    live_lp: Option<&session::LpSession>,
    warm: Option<&super::CompletionBasis>,
    weights: clock::FamilyWeights,
) -> u64 {
    let ints = km.num_integer_cols();
    let scans = km
        .num_cols()
        .saturating_add(ints)
        .saturating_add(ints.saturating_mul(2));
    let scan_sub = weights.charge_for(
        clock::CounterFamily::Scan,
        u64::try_from(scans).unwrap_or(u64::MAX),
    );
    let lp_sub = match (live_lp, warm) {
        (Some(_), Some(super::CompletionBasis::Cold(_))) | (None, _) => 0,
        (Some(lp), None) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
        (Some(lp), Some(super::CompletionBasis::Working(_))) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_mul(2)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
    };
    scan_sub.saturating_add(lp_sub)
}

/// Completes the continuous columns of a deferred integer skeleton.
///
/// With a live LP the integers are fixed on its trail and re-solved warm
/// ([`milp_model::lp_bridge::completion_working::complete_on_working_lp`]); the cold reduced completion runs without one or
/// when the warm vertex cannot be certified.
pub(crate) fn complete_pending_skeleton(
    km: &model::Model,
    skeleton: &PendingSkeleton,
    ctx: SkeletonCompletionCtx<'_>,
    clock: &mut clock::DetClock,
) -> Result<super::SkeletonCompletion, heur::HeurError> {
    let settled = |candidate| super::SkeletonCompletion {
        candidate,
        end: super::AttemptEnd::Settled,
        resume_basis: None,
    };
    if skeleton.values.len() != km.num_cols() {
        return Ok(settled(None));
    }
    if !objective::has_continuous_columns(km) {
        return check::verify_integer_values_at(
            km,
            &skeleton.values,
            skeleton.active_slot,
            skeleton.source,
            skeleton.rule,
            clock,
        )
        .map(settled);
    }

    // The attempt frame holds the fixing scan too, so the grant bounds the whole attempt.
    let eff_work = ctx.work_cap;
    let cancel = ctx.cancel;
    let mut attempt = clock.push_frame(eff_work);
    let mut fixed = Vec::new();
    for (slot_idx, spec) in km.columns().iter().enumerate() {
        if spec.integrality == problem::column::Integrality::Integer
            && let Some(&val) = skeleton.values.get(slot_idx)
        {
            fixed.push((spec.id, val));
        }
    }

    // One op per column inspected plus one per fixing pushed.
    attempt.clock_mut().record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().saturating_add(fixed.len()).max(1)).unwrap_or(u64::MAX),
    );
    let mut resume_basis = None;
    let (working_warm, cold_warm) = match ctx.warm {
        Some(super::CompletionBasis::Working(state)) => (Some(state), None),
        Some(super::CompletionBasis::Cold(state)) => (None, Some(state)),
        None => (None, None),
    };
    // A reduced-LP basis resumes on the reduced LP only; a working basis needs the live LP.
    let live_lp = ctx.live_lp.filter(|_| cold_warm.is_none());
    let warm_status = match live_lp {
        Some(lp) => {
            let done = working::run_on_working_lp(
                lp,
                working::WorkingSolveInput {
                    km,
                    active_slot: skeleton.active_slot,
                    fixed: &fixed,
                    budget: policy::DetBudget::from_sub_ticks(
                        attempt
                            .budget_remaining_sub_ticks()
                            .unwrap_or(eff_work.sub_ticks()),
                    ),
                    warm: working_warm,
                    cancel,
                },
                attempt.clock_mut(),
            )?;
            resume_basis = done.resume_basis.map(super::CompletionBasis::Working);
            match done.status {
                completion::CompletionStatus::Undecided
                    if resume_basis.is_none()
                        && !attempt.is_expired()
                        && !clock::CancelToken::any_cancelled(ctx.cancel) =>
                {
                    None
                }
                status => Some(status),
            }
        }
        None => None,
    };
    let status = match warm_status {
        Some(status) => status,
        None => {
            let (_, default_pivots) = completion_budgets(km, ctx.lp_policy, None);
            let rem_work = attempt
                .budget_remaining_sub_ticks()
                .map_or(eff_work, clock::QuantizedCap::from_sub_ticks);
            let req = completion::CompletionRequest::new(km, &fixed, ctx.lp_policy)
                .with_objective(skeleton.active_slot);
            let done = completion::solve_exact_completion_resumable(
                &req,
                completion::CompletionBudget {
                    work_cap: rem_work,
                    pivot_cap: default_pivots,
                },
                cold_warm,
                cancel,
                attempt.clock_mut(),
            );
            resume_basis = done.resume_basis.map(super::CompletionBasis::Cold);
            done.status
        }
    };
    let expired = resume_basis.is_some() || attempt.is_expired();
    let _ = attempt.finish();

    let candidate = match status {
        completion::CompletionStatus::OptimalExact { values } => {
            check::verify_rational_candidate_at(
                km,
                None,
                values,
                CompletionTarget::new(skeleton.source, skeleton.rule, false, skeleton.active_slot),
                clock,
            )?
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => None,
    };

    let end = if expired && candidate.is_none() {
        super::AttemptEnd::Expired
    } else {
        super::AttemptEnd::Settled
    };

    Ok(super::SkeletonCompletion {
        candidate,
        end,
        resume_basis,
    })
}
