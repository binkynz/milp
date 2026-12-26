//! Two-stage linear/objective Feasibility Pump primal heuristic.
//!
//! Alternates projection onto the LP polytope (warm-started via [`pump_lp::ProjectionLp`])
//! and lock/propagation-guided integer rounding, advancing smoothly from Stage A
//! (`BinaryOnly`) to Stage B (`AllIntegers`) without arbitrary active-column-count
//! blacklists (`FP2_ACTIVE_COL_LIMIT` removed), without blind perturbation noise on
//! zero-deviation coordinates, and without bypassing parent [`clock::DetClock`] frames.
//!
//! Follows Fischetti, Glover, and Lodi (2005), *The Feasibility Pump*,
//! Mathematical Programming 104:91-104, and Achterberg and Berthold (2007),
//! *Improving the Feasibility Pump*, Discrete Optimization 4(1):77-86.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space, util};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::adapter_budget;
use crate::verify::completion_stage::{self, RuleOutcome, setup};
use crate::{self as heur, pump_lp, verify};

mod repair;
mod round;
mod stage;

const PUMP_INITIAL_ALPHA_PPM: u32 = 500;
const PUMP_ALPHA_DECAY_PER_MILLE: u32 = 750;
const PUMP_MIN_PERTURBATION_FLIPS: usize = 10;
const PUMP_MAX_PERTURBATION_FLIPS: usize = 30;
const PUMP_MIN_STALL_ROUNDS_BINARY: u32 = 6;
const PUMP_MIN_STALL_ROUNDS_GENERAL: u32 = 10;

/// Tuning parameters controlling feasibility pump execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PumpConfig {
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling continuous LP completion caps.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
}

impl PumpConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_lp_cost_hint(mut self, sub_ticks: Option<u64>) -> Self {
        self.lp_cost_hint_sub_ticks = sub_ticks;
        self
    }
}

/// Bundled request parameters for feasibility pump execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct PumpRequest<'a> {
    /// Optional relaxation iterate in working column order.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Heuristic policy governing rounds and enable switches.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy governing simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Optional pre-cut warm basis matching `km` to avoid cold-starting projection LPs.
    pub warm_basis: Option<&'a basis::BasisState>,
    /// Optional shared lowered LP model avoiding redundant simplex lowering.
    pub lowered: Option<&'a Arc<direct::LoweredModel>>,
    /// Tuning parameters for objective blending and cycle perturbation.
    pub cfg: PumpConfig,
}

pub(crate) struct PumpSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Search sub-ticks left before the completion reserve of `mixed_split`; `None` when unsplit.
fn search_remaining(
    mixed_split: Option<(u64, u64)>,
    frame_start: u64,
    clock: &clock::DetClock,
) -> Option<u64> {
    mixed_split.map(|(search_cap, _)| {
        search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
    })
}

/// Solves the original relaxation without spending into the completion reserve.
///
/// A truncated solve hands over its last iterate, if any. `Complete(None)` is a solve that ended
/// on its own without a usable point.
fn solve_original_in_search_frame(
    lp_engine: &mut pump_lp::ProjectionLp,
    pivots_cap: u32,
    search_rem: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<Option<Vec<f64>>>, heur::HeurError> {
    if search_rem == Some(0) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    let mut frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
    let solved = lp_engine.solve_original(pivots_cap, cancel, frame.clock_mut());
    let _ = frame.finish();
    let pump_lp::ProjectionSolve { point, status } = solved?;
    let cancelled = point.is_none() && clock::CancelToken::any_cancelled(cancel);

    Ok(
        if cancelled || status == pump_lp::ProjectionStatus::Truncated {
            adapter_budget::cut_short(cancel, point.map(Some))
        } else {
            clock::Budgeted::Complete(point)
        },
    )
}

/// Builds the projection LP of `req` and loads the basis it starts from.
///
/// [`pump_lp::ProjectionLp`] replaces objectives in place (non-trailed on simplex), so `live_lp`
/// only lends its lowered model and warm basis.
fn start_engine(
    km: &model::Model,
    req: &PumpRequest<'_>,
    active_slot: usize,
    live_lp: Option<&mut session::LpSession>,
    clock: &mut clock::DetClock,
) -> Result<pump_lp::ProjectionLp, heur::HeurError> {
    let (mut lp_engine, live_basis) = if let Some(live) = live_lp {
        let lowered_arc = req
            .lowered
            .map_or_else(|| Arc::clone(live.lowered()), Arc::clone);
        let engine = pump_lp::ProjectionLp::from_lowered(lowered_arc, *req.lp_policy);
        let captured = req
            .warm_basis
            .is_none()
            .then(|| live.capture_basis(basis::CaptureWeights::Include));
        (engine, captured)
    } else {
        let engine = match req.lowered {
            Some(lowered) => {
                pump_lp::ProjectionLp::from_lowered(Arc::clone(lowered), *req.lp_policy)
            }
            None => pump_lp::ProjectionLp::new(km, *req.lp_policy)?,
        };
        (engine, None)
    };
    // Building the projection LP session sweeps every column, row, and nonzero once
    // (scaling and the crash basis).
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            km.total_nnz()
                .saturating_add(num_rows(km))
                .saturating_add(km.num_cols()),
        )
        .unwrap_or(u64::MAX),
    );
    if active_slot > 0 {
        lp_engine.activate_objective(active_slot)?;
    }
    if let Some(basis_state) = req.warm_basis.or(live_basis.as_ref()) {
        lp_engine.load_basis_or_adapt(basis_state)?;
    }

    Ok(lp_engine)
}

fn num_rows(km: &model::Model) -> usize {
    km.num_linear().saturating_add(km.num_cardinalities())
}

/// Tightens the projection LP to the boxes of `trail`; returns whether any side moved.
fn tighten_engine(
    km: &model::Model,
    trail: &trail::Trail,
    lp_engine: &mut pump_lp::ProjectionLp,
    clock: &mut clock::DetClock,
) -> Result<bool, session::SessionError> {
    let mut tightened = false;
    for spec in km.columns() {
        let Some(cbox) = trail.box_of(spec.id) else {
            continue;
        };
        let lo = cbox
            .lower
            .finite()
            .filter(|&v| spec.lower.finite().is_none_or(|s| v > s));
        let hi = cbox
            .upper
            .finite()
            .filter(|&v| spec.upper.finite().is_none_or(|s| v < s));
        if lo.is_some() || hi.is_some() {
            tightened = true;
            lp_engine.tighten_column_bounds(
                spec.id,
                lo.map_or(domain::Endpoint::Free, domain::Endpoint::Finite),
                hi.map_or(domain::Endpoint::Free, domain::Endpoint::Finite),
            )?;
        }
    }
    clock.record_scan(km.num_cols());

    Ok(tightened)
}

fn projection_pivots_cap(km: &model::Model, lp_policy: &policy::LpBridgePolicy) -> u32 {
    let proj_pivots = u32::try_from(num_rows(km).saturating_mul(2).max(km.num_cols() / 8))
        .unwrap_or(u32::MAX)
        .max(2_000);

    lp_policy.max_node_pivots.get().min(proj_pivots)
}

fn projection_work_cap(lp_policy: &policy::LpBridgePolicy, cfg: PumpConfig) -> clock::QuantizedCap {
    let frame_wu = clock::DetClock::sub_ticks_to_work_units(frame_total_budget(lp_policy, cfg));
    let hint_wu = cfg
        .lp_cost_hint_sub_ticks
        .map_or(0, clock::DetClock::sub_ticks_to_work_units)
        .min((frame_wu / 3).max(16_384));
    let proj_work_wu = (frame_wu / 6).max(16_384).max(hint_wu);

    clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(proj_work_wu))
        .min(lp_policy.node_work_cap.as_cap())
}

/// The local rule frame, or one node LP for an unbudgeted run.
fn frame_total_budget(lp_policy: &policy::LpBridgePolicy, cfg: PumpConfig) -> u64 {
    cfg.frame_budget_sub_ticks
        .unwrap_or_else(|| lp_policy.node_work_cap.sub_ticks())
}

/// The point the pump starts from: the caller's relaxation iterate, else the relaxation optimum.
///
/// The loaded basis is dual feasible for the original objective only, and `tightened` boxes leave
/// it primal infeasible: a relaxation iterate then still solves the original LP, which restores
/// primal feasibility before the distance objective replaces it.
fn starting_point(
    km: &model::Model,
    req: &PumpRequest<'_>,
    tightened: bool,
    lp_engine: &mut pump_lp::ProjectionLp,
    frame: &adapter_budget::FrameBudget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<Option<Vec<f64>>>, heur::HeurError> {
    let solved = if tightened || req.relaxation.is_none() {
        let pivots_cap = projection_pivots_cap(km, req.lp_policy);
        let search_rem = frame.search_left(clock);
        solve_original_in_search_frame(lp_engine, pivots_cap, search_rem, cancel, clock)?
    } else {
        clock::Budgeted::Complete(Some(Vec::new()))
    };
    let Some(rel) = req.relaxation else {
        return Ok(solved);
    };

    Ok(solved.map(|point| {
        point.map(|_| {
            let seeded: Vec<f64> = km
                .columns()
                .iter()
                .map(|spec| rel.value(spec.id).unwrap_or(0.0))
                .collect();
            clock.record_scan(seeded.len().max(1));
            seeded
        })
    }))
}

/// The active objective in the forms the pump blends, with the integer classes it rounds.
struct PumpProfile {
    obj_coeffs: Vec<f64>,
    obj_i64: Vec<i64>,
    obj_norm: f64,
    has_nonzero_obj: bool,
    has_binaries: bool,
    has_general_ints: bool,
}

impl PumpProfile {
    fn new(km: &model::Model, active_slot: usize, clock: &mut clock::DetClock) -> Self {
        let obj_coeffs = verify::objective_coeffs_f64_at(km, active_slot);
        let obj_i64 = verify::objective_coeffs_i64_at(km, active_slot);
        let num_ints = km
            .columns()
            .iter()
            .filter(|s| s.integrality == problem::column::Integrality::Integer)
            .count()
            .max(1);
        let raw_obj_norm: f64 = obj_coeffs.iter().map(|c| c * c).sum::<f64>().sqrt();
        let has_nonzero_obj = raw_obj_norm > 1e-10;
        let obj_norm = if has_nonzero_obj {
            (raw_obj_norm / (num_ints as f64).sqrt()).max(1e-9)
        } else {
            1.0
        };
        let has_binaries = km.columns().iter().any(|s| s.binary);
        let has_general_ints = km
            .columns()
            .iter()
            .any(|s| s.integrality == problem::column::Integrality::Integer && !s.binary);
        // Two dense objective vectors, the objective norm, and two column-class sweeps.
        clock.record(
            clock::CounterFamily::Scan,
            verify::objective_coeffs_ops(km, active_slot)
                .saturating_mul(2)
                .saturating_add(util::sat_u64(km.num_cols().saturating_mul(3))),
        );

        Self {
            obj_coeffs,
            obj_i64,
            obj_norm,
            has_nonzero_obj,
            has_binaries,
            has_general_ints,
        }
    }

    /// Whether each stage in turn rounds binaries only: binaries come first where the model also
    /// has general integers.
    const fn stages(&self) -> &'static [bool] {
        if self.has_binaries && self.has_general_ints {
            &[true, false]
        } else {
            &[false]
        }
    }
}

fn stage_budget(
    km: &model::Model,
    req: &PumpRequest<'_>,
    frame: &adapter_budget::FrameBudget,
) -> stage::PumpStageBudget {
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let frame_total_budget = frame_total_budget(req.lp_policy, req.cfg);
    let max_prop_sub = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_prop_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 4).clamp(512, 262_144));

    stage::PumpStageBudget {
        frame_start: frame.start_sub_ticks,
        frame_total_budget,
        mixed_split: frame.split,
        pivots_cap: projection_pivots_cap(km, req.lp_policy),
        rounds_limit: req.heur_policy.dive_and_pump.feasibility_pump_rounds.get(),
        prop_round_cap: (frame_total_budget / 4)
            .min(max_prop_sub)
            .min(nnz_prop_sub)
            .max(1),
        mid_repair_budget_sub: clock::DetClock::work_units_to_sub_ticks(
            nnz.saturating_mul(16).max(8_192),
        )
        .min((frame_total_budget / 3).max(1)),
        nnz,
    }
}

/// What the restarts of one pump run work on and collect.
struct PumpRun {
    trail: trail::Trail,
    prop: propagation::Propagation,
    lp_engine: pump_lp::ProjectionLp,
    seed_lp: Vec<f64>,
    comp_state: repair::PumpCompletionState,
    findings: verify::completion_stage::Findings,
}

/// Runs the pump from the starting point, then once more from a perturbed one.
fn run_restarts(
    ctx: &stage::PumpStageCtx<'_>,
    budget: &stage::PumpStageBudget,
    frame: &adapter_budget::FrameBudget,
    stages: &[bool],
    run: &mut PumpRun,
    clock: &mut clock::DetClock,
) -> Result<stage::StageEnd, heur::HeurError> {
    let km = ctx.verify_ctx.km;
    let cancel = ctx.verify_ctx.cancel;
    let mut restart_rng =
        clock::DeterministicRng::new(0x4650_3230_5273_7472_u64, 0, 0, clock.worker());
    let mut cur_lp = run.seed_lp.clone();
    let mut mid_repair_spent_sub = 0_u64;

    for restart in 0..2_u32 {
        if !run.findings.is_empty()
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(cancel)
            || frame.total_left(clock) == Some(0)
            || frame.search_left(clock) == Some(0)
        {
            break;
        }
        if restart > 0 {
            cur_lp = round::perturb_seed_primals(&run.seed_lp, &run.trail, km, &mut restart_rng);
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(run.seed_lp.len().div_ceil(8).max(1)).unwrap_or(1),
            );
        }

        for &binary_only in stages {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let mut stage_mut = stage::PumpStageMut {
                trial_trail: &mut run.trail,
                prop: &mut run.prop,
                lp_engine: &mut run.lp_engine,
                cur_lp: &mut cur_lp,
                comp_state: &mut run.comp_state,
                best_cand: &mut run.findings.best,
                skeletons: &mut run.findings.skeletons,
                mid_repair_spent_sub: &mut mid_repair_spent_sub,
            };
            match stage::run_pump_stage(ctx, budget, &mut stage_mut, restart, binary_only, clock)? {
                stage::StageEnd::Finished => {}
                end => return Ok(end),
            }
        }
    }

    Ok(stage::StageEnd::Finished)
}

/// Work limits of the run. It splits off a completion reserve only when it completes inline.
fn frame_budget(
    km: &model::Model,
    cfg: PumpConfig,
    defer_completion: bool,
    start_sub_ticks: u64,
) -> adapter_budget::FrameBudget {
    let split = if defer_completion {
        None
    } else {
        adapter_budget::split_pump_frame_budget(km, cfg.frame_budget_sub_ticks)
    };

    adapter_budget::FrameBudget {
        start_sub_ticks,
        total_sub_ticks: cfg.frame_budget_sub_ticks,
        split,
    }
}

/// The starting propagation of a run whose frame ends at `end_sub_ticks`.
fn base_request<'a>(
    km: &'a model::Model,
    st: &'a structure::Structure,
    opts: &PumpSuiteOpts<'a>,
    built_trail: Option<trail::Trail>,
    end_sub_ticks: u64,
    clock: &clock::DetClock,
) -> setup::BaseRequest<'a> {
    setup::BaseRequest {
        km,
        st,
        shared_model: opts.shared_model,
        root_prop: opts.root_prop,
        local_boxes: opts.local_boxes,
        active_slot: opts.active_slot,
        built_trail,
        first_run: setup::FirstRun::CappedUntil {
            cap_sub_ticks: setup::initial_propagation_cap_sub_ticks(clock, km),
            end_sub_ticks,
        },
    }
}

/// Runs the pump and keeps its best verified point, else the skeletons to complete.
///
/// [`clock::Budgeted::Complete`] means that no work cap or cancellation ended the search; a run
/// cut short hands over what it found. An LP completion undecided under its own cap counts as no
/// solution.
pub(crate) fn run_feasibility_pump_with_live_lp(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: PumpRequest<'_>,
    opts: PumpSuiteOpts<'_>,
    live_lp: Option<&mut session::LpSession>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<RuleOutcome>, heur::HeurError> {
    let start_sub_ticks = clock.spent_sub_ticks();
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    if req.heur_policy.dive_and_pump.feasibility_pump_enabled == policy::Switch::Off {
        return Ok(clock::Budgeted::Complete(RuleOutcome::None));
    }
    let comp_target = completion_stage::CompletionTarget::new(
        heur::CandidateSource::FeasibilityPump,
        Some(heur::RuleFamily::FeasibilityPump),
        opts.defer_completion,
        opts.active_slot,
    );
    let ready = match RuleOutcome::start_or_end(completion_stage::prepare_completion_context(
        km,
        st_opt,
        comp_target,
        cancel,
        clock,
    )) {
        Ok(ready) => ready,
        Err(end) => return Ok(end),
    };
    let mut built_trail = None;
    if opts.local_boxes.is_some() {
        built_trail = setup::trail_from_model_and_boxes(km, opts.local_boxes)?;
        if built_trail.is_none() {
            return Ok(clock::Budgeted::Complete(RuleOutcome::None));
        }
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );
    }

    let mut lp_engine = start_engine(km, &req, opts.active_slot, live_lp, clock)?;
    let tightened = match &built_trail {
        Some(trail) => tighten_engine(km, trail, &mut lp_engine, clock)?,
        None => false,
    };
    lp_engine.set_projection_work_cap(projection_work_cap(req.lp_policy, req.cfg));
    let frame = frame_budget(km, req.cfg, opts.defer_completion, start_sub_ticks);
    let solved = starting_point(km, &req, tightened, &mut lp_engine, &frame, cancel, clock)?;
    let interrupted = !solved.is_complete();
    let seed_lp = match RuleOutcome::start_or_end(solved) {
        Ok(point) => point,
        Err(end) => return Ok(end),
    };

    let profile = PumpProfile::new(km, opts.active_slot, clock);
    let budget = stage_budget(km, &req, &frame);
    if frame.left_of(budget.frame_total_budget, clock) == 0 || clock.is_frame_expired() {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    let end_sub_ticks = start_sub_ticks.saturating_add(budget.frame_total_budget);
    let base_req = base_request(km, &ready.st, &opts, built_trail, end_sub_ticks, clock);
    let base = match RuleOutcome::start_or_end(
        setup::base_propagation(base_req, clock)?.into_budgeted(cancel),
    ) {
        Ok(base) => base,
        Err(end) => return Ok(end),
    };
    clock.record_scan(seed_lp.len().max(1));

    let verify_ctx = repair::PumpVerifyCtx {
        km,
        lp_policy: req.lp_policy,
        comp_target,
        lp_cost_hint_sub_ticks: req.cfg.lp_cost_hint_sub_ticks,
        cancel,
    };
    let ctx = stage::PumpStageCtx {
        verify_ctx: &verify_ctx,
        st: &ready.st,
        opts: &opts,
        cfg: &req.cfg,
        obj_i64: &profile.obj_i64,
        obj_coeffs: &profile.obj_coeffs,
        obj_norm: profile.obj_norm,
        level_id: ready.level_id,
        has_nonzero_obj: profile.has_nonzero_obj,
        has_general_ints: profile.has_general_ints,
        has_continuous: verify::has_continuous_columns(km),
    };
    let interrupted = interrupted || !base.settled;
    let run = PumpRun {
        trail: base.trail,
        prop: base.prop,
        lp_engine,
        seed_lp,
        comp_state: repair::PumpCompletionState::default(),
        findings: completion_stage::Findings::default(),
    };

    search_and_repair(
        &ctx,
        &budget,
        &frame,
        profile.stages(),
        run,
        interrupted,
        clock,
    )
}

/// Runs the restarts, then repairs the nearest point they left when they found nothing.
fn search_and_repair(
    ctx: &stage::PumpStageCtx<'_>,
    budget: &stage::PumpStageBudget,
    frame: &adapter_budget::FrameBudget,
    stages: &[bool],
    mut run: PumpRun,
    setup_interrupted: bool,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<RuleOutcome>, heur::HeurError> {
    let cancel = ctx.verify_ctx.cancel;
    let stopped = |clock: &clock::DetClock| {
        clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel)
    };
    let truncated = match run_restarts(ctx, budget, frame, stages, &mut run, clock)? {
        stage::StageEnd::Candidate(cand) => {
            return Ok(RuleOutcome::Candidate(cand).budgeted(stopped(clock), cancel));
        }
        stage::StageEnd::TruncatedProjection => true,
        stage::StageEnd::Finished => false,
    };
    // Later rounds stop on these too, so a spent search share shows here whatever ended the loop.
    let interrupted = setup_interrupted
        || truncated
        || frame.search_left(clock) == Some(0)
        || frame.total_left(clock) == Some(0);

    if run.findings.is_empty()
        && !stopped(clock)
        && let Some((_, near_vals)) = run.comp_state.best_near
    {
        let repair_cap_sub =
            clock::DetClock::work_units_to_sub_ticks(budget.nnz.saturating_mul(64).max(32_768))
                .min(budget.frame_total_budget.max(1));
        match ctx.walk_from(near_vals, repair_cap_sub, clock)? {
            RuleOutcome::Candidate(cand) => {
                return Ok(RuleOutcome::Candidate(cand).budgeted(stopped(clock), cancel));
            }
            found => {
                run.findings.record(found, clock);
            }
        }
    }

    Ok(run
        .findings
        .into_outcome()
        .budgeted(interrupted || stopped(clock), cancel))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use super::repair;
    use super::round;
    use crate::budget_contract_tests;

    fn run_feasibility_pump(
        km: &model::Model,
        st_opt: Option<&structure::Structure>,
        req: super::PumpRequest<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let opts = super::PumpSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        let ended =
            super::run_feasibility_pump_with_live_lp(km, st_opt, req, opts, None, cancel, clock)?;
        match ended.into_partial() {
            Some(crate::verify::completion_stage::RuleOutcome::Candidate(c)) => Ok(Some(c)),
            _ => Ok(None),
        }
    }

    #[test]
    fn pump_finds_feasible_mixed_integer_solution() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let y = b.add_integer(0, 5).expect("y");
        let c = b.add_continuous(0_i64, 10_i64).expect("c");

        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (y, 1_i64), (c, 1_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("eq");
        b.add_linear(
            [(y, 1_i64), (c, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("link");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (x1, 2_i64), (y, 1_i64), (c, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let res = run_feasibility_pump(
            &km,
            None,
            super::PumpRequest {
                relaxation: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn pump_stage1_unlocks_stage0_binaries_when_stage0_fails_full_feasibility() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let y = b.add_integer(0, 10).expect("y");
        // x0 + x1 == 1; y >= 5 - 5*x0; y <= 2 + 5*x1 ->
        // if x0=1, x1=0 -> y >= 0, y <= 2 (feasible: y in 0..=2).
        // if x0=0, x1=1 -> y >= 5, y <= 7 (Wait: let's make x0=0 infeasible for integer y!).
        // Set y >= 3*x1 + 2, y <= 3*x0 + 1? No: if x0=0, x1=1 -> y >= 5 and y <= 1 (infeasible!).
        // If x0=1, x1=0 -> y >= 2 and y <= 4 (feasible!).
        // With initial LP seed [0.0, 1.0, 3.0], Stage 0 sees binary-integral [0, 1] which is
        // infeasible on y, and must NOT permanently lock x0=0, x1=1 before Stage 1!
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq");
        b.add_linear(
            [(y, 1_i64), (x1, -3_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("lb");
        b.add_linear(
            [(y, 1_i64), (x0, -3_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("ub");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let seed = milp_core::space::Relaxed::new(vec![0.0, 1.0, 3.0]);
        let res = run_feasibility_pump(
            &km,
            None,
            super::PumpRequest {
                relaxation: Some(&seed),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "Stage 1 must flip Stage 0 binary seed to find feasible solution"
        );
    }

    #[test]
    fn pump_reserves_completion_budget_on_mixed_integer_model() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(32_768);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let res = run_feasibility_pump(
            &km,
            None,
            super::PumpRequest {
                relaxation: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default().with_frame_budget(Some(budget)),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "pump with frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn pump_alpha_schedule_decays_smoothly_and_full_restart_escapes_cycles() {
        let mut a = super::PUMP_INITIAL_ALPHA_PPM;
        assert_eq!(a, 500);
        a = round::next_alpha_ppm(a, 0, super::PUMP_ALPHA_DECAY_PER_MILLE);
        assert_eq!(a, 375);
        a = round::next_alpha_ppm(a, 1, super::PUMP_ALPHA_DECAY_PER_MILLE);
        assert_eq!(a, 281);
        for stall in 2..6 {
            a = round::next_alpha_ppm(a, stall, super::PUMP_ALPHA_DECAY_PER_MILLE);
            assert!(a > 0, "alpha must decay smoothly before stall {stall}");
        }
        assert_eq!(
            round::next_alpha_ppm(a, 6, super::PUMP_ALPHA_DECAY_PER_MILLE),
            0
        );
        assert_eq!(
            round::next_alpha_ppm(0, 0, super::PUMP_ALPHA_DECAY_PER_MILLE),
            0
        );

        for n in [4_usize, 8, 12] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_integer(0, 5).expect("x")).collect();
            let cont = b.add_continuous(0, 10).expect("cont");
            let mut terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
            terms.push((cont, 1_i64));
            b.add_linear(
                terms,
                problem::scalar::LinearRange::ge(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cov");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let tr = milp_model::kernel::trail::Trail::from_model(&km);
            let mut seed = vec![0.45_f64; n];
            seed.push(1.0);
            let mut rng1 = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::new(0));
            let mut rng2 = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::new(0));
            let p1 = super::round::perturb_seed_primals(&seed, &tr, &km, &mut rng1);
            let p2 = super::round::perturb_seed_primals(&seed, &tr, &km, &mut rng2);
            assert_eq!(p1, p2);
            for slot in 0..n {
                assert!(
                    p1.get(slot)
                        .copied()
                        .is_some_and(|v| (0.0..=5.0).contains(&v)),
                    "perturbed int bound check failed for n={n} slot={slot}"
                );
            }

            let mask: Vec<bool> = (0..n).map(|_| true).chain(std::iter::once(false)).collect();
            let initial_target: Vec<i64> = std::iter::repeat_n(0_i64, n + 1).collect();
            let mut target = initial_target.clone();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut prng = clock::DeterministicRng::new(11, 0, 0, clock::WorkerId::new(0));
            let mut ctx = round::PerturbContext {
                km: &km,
                trial_trail: &tr,
                cur_lp: &seed,
                active_mask: &mask,
                min_flips: super::PUMP_MIN_PERTURBATION_FLIPS,
                max_flips: super::PUMP_MAX_PERTURBATION_FLIPS,
                full_restart: true,
                target: &mut target,
                rng: &mut prng,
            };
            round::perturb_cycling_target(&mut ctx, &mut clk);
            assert_ne!(
                target, initial_target,
                "full restart must escape stalled integer target on n={n}"
            );
            for slot in 0..n {
                assert!(
                    target
                        .get(slot)
                        .copied()
                        .is_some_and(|v| (0..=5).contains(&v)),
                    "full restart must stay within box on n={n}"
                );
            }
        }
    }

    #[test]
    fn pump_uses_coarse_scan_instead_of_per_column_polish() {
        let n = 48_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let budget = clock::DetClock::work_units_to_sub_ticks(65_536);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let rel = milp_core::space::Relaxed::new(vec![1.0; n]);
        let before_polish = frame.clock_mut().family_count(clock::CounterFamily::Polish);
        let before_scan = frame.clock_mut().family_count(clock::CounterFamily::Scan);
        let res = run_feasibility_pump(
            &km,
            None,
            super::PumpRequest {
                relaxation: Some(&rel),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default().with_frame_budget(Some(budget)),
            },
            None,
            frame.clock_mut(),
        )
        .expect("pump ok");
        assert!(res.is_some());
        assert_eq!(
            frame.clock_mut().family_count(clock::CounterFamily::Polish),
            before_polish
        );
        assert!(
            frame.clock_mut().family_count(clock::CounterFamily::Scan) - before_scan
                >= u64::try_from(n.div_ceil(16)).unwrap_or(1)
        );
        let _ = frame.finish();
    }

    #[test]
    fn quick_violated_local_repair_resolves_coupled_sideways_chain() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        // x0 fixed at 1; starting at [1, 1, 0] violates x0 + x1 <= 1 while x1 + x2 >= 1 holds.
        // Moving x1 = 0 makes a sideways step (dv == 0) that unlocks x2 = 1 (dv == -1).
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pack");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut tr = milp_model::kernel::trail::Trail::from_model(&km);
        let _ = tr.push_decision(milp_model::kernel::trail::Literal::lower(x0, 1));
        let mut vals = vec![1_i64, 1_i64, 0_i64];
        let obj = [1_i64, 1_i64, 1_i64];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let mut inc =
            crate::row_eval::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut frame)
                .expect("inc");
        assert_eq!(inc.total_violated(), 1);
        repair::quick_violated_local_repair(&km, tr.boxes(), &mut vals, &mut inc, &obj, &mut frame);
        let _ = frame.finish();
        assert!(inc.is_all_satisfied(), "vals={vals:?}");
        assert_eq!(vals, vec![1_i64, 0_i64, 1_i64]);
    }

    #[test]
    fn pump_continues_after_lp_infeasible_skeleton_and_finds_feasible_when_not_deferred() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        // Pure-integer cover holds at [1, 0], [0, 1], [1, 1].
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        // Continuous linking: z >= 5*x0 and z <= 2 + 10*x1 => [1, 0] is LP-infeasible (5 <= z <= 2),
        // while LP optimum is fractional (x0 = 0.8, x1 = 0.2, z = 4.0) which rounds directly to [1, 0].
        b.add_linear(
            [(z, 1_i64), (x0, -5_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("lb_z");
        b.add_linear(
            [(z, 1_i64), (x1, -10_i64)],
            problem::scalar::LinearRange::le(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("ub_z");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 100_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(65_536);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let cand = run_feasibility_pump(
            &km,
            None,
            super::PumpRequest {
                relaxation: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default().with_frame_budget(Some(budget)),
            },
            None,
            frame.clock_mut(),
        )
        .expect("pump ok")
        .expect("pump must keep pumping past first LP-infeasible rounded skeleton");
        let _ = frame.finish();
        assert_eq!(
            cand.values.get(1).cloned(),
            Some(milp_exact::number::Rational::one())
        );
        assert!(clk.family_count(clock::CounterFamily::Engine) > 0);
    }

    #[test]
    fn pump_completion_cap_scales_with_lp_cost_hint_and_live_lp_stays_intact() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let big_cap = wu(4_194_304);
        assert_eq!(
            repair::pump_completion_cap_sub(100, big_cap, Some(wu(10_000))),
            wu(crate::adapter::SIBLING_COMPLETION_MIN_WU)
        );
        assert_eq!(
            repair::pump_completion_cap_sub(100, big_cap, Some(wu(100_000))),
            wu(400_000)
        );
        assert_eq!(
            repair::pump_completion_cap_sub(100, big_cap, Some(wu(1_000_000))),
            wu(4_000_000)
        );
        assert_eq!(
            repair::pump_completion_cap_sub(100, wu(50_000), Some(wu(100_000))),
            wu(50_000)
        );
        assert_eq!(
            repair::pump_completion_cap_sub(100, big_cap, None),
            wu(8_192)
        );
        assert_eq!(
            repair::pump_completion_cap_sub(2_000, big_cap, None),
            wu(64_000)
        );

        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();
        let mut live_lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol)
            .expect("live_lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let root_req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let _ = live_lp
            .solve(root_req, None, frame.clock_mut())
            .expect("root solve ok");
        let orig_primal = live_lp.primal_iterate().expect("primal");

        let out = super::run_feasibility_pump_with_live_lp(
            &km,
            None,
            super::PumpRequest {
                relaxation: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::PumpConfig::default()
                    .with_frame_budget(Some(wu(65_536)))
                    .with_lp_cost_hint(Some(wu(4_096))),
            },
            super::PumpSuiteOpts {
                shared_model: None,
                root_prop: None,
                local_boxes: None,
                defer_completion: false,
                active_slot: 0,
            },
            Some(&mut live_lp),
            None,
            frame.clock_mut(),
        )
        .expect("pump with live_lp ok");
        let _ = frame.finish();
        assert!(matches!(
            out.into_partial(),
            Some(crate::verify::completion_stage::RuleOutcome::Candidate(_))
        ));
        assert_eq!(live_lp.primal_iterate(), Some(orig_primal));
    }

    #[test]
    fn pump_lands_inside_tightened_local_boxes_from_a_live_basis() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for n in [6_usize, 24, 60] {
            // Sliding covers whose relaxation optimum violates every tightened box.
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            for (i, window) in cols.windows(3).enumerate() {
                b.add_linear(
                    window.iter().map(|&c| (c, 2_i64)),
                    problem::scalar::LinearRange::ge(3_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).expect("tag"),
                    )),
                )
                .expect("cover");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, if i % 3 == 0 { 1_i64 } else { 5 })),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let lp_pol = policy::LpBridgePolicy::default();
            let heur_pol = policy::HeurPolicy::default();
            let mut live =
                milp_model::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol)
                    .expect("live");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let root_req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
                .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
            let _ = live.solve(root_req, None, &mut clk).expect("root solve");
            let rel = milp_core::space::Relaxed::new(live.primal_iterate().expect("primal"));
            let mut run = |zeroed: &dyn Fn(usize) -> bool, clk: &mut clock::DetClock| {
                let boxes: Vec<_> = km
                    .columns()
                    .iter()
                    .enumerate()
                    .map(|(i, spec)| trail::ColBox {
                        lower: spec.lower,
                        upper: if zeroed(i) {
                            domain::Endpoint::Finite(0)
                        } else {
                            spec.upper
                        },
                        integrality: spec.integrality,
                    })
                    .collect();
                super::run_feasibility_pump_with_live_lp(
                    &km,
                    None,
                    super::PumpRequest {
                        relaxation: Some(&rel),
                        heur_policy: &heur_pol,
                        lp_policy: &lp_pol,
                        warm_basis: None,
                        lowered: None,
                        cfg: super::PumpConfig::default().with_frame_budget(Some(wu(262_144))),
                    },
                    super::PumpSuiteOpts {
                        shared_model: None,
                        root_prop: None,
                        local_boxes: Some(&boxes),
                        defer_completion: false,
                        active_slot: 0,
                    },
                    Some(&mut live),
                    None,
                    clk,
                )
                .expect("pump ok")
            };
            let found = run(&|i| i % 3 == 0, &mut clk);
            let Some(crate::verify::completion_stage::RuleOutcome::Candidate(cand)) =
                found.into_partial()
            else {
                panic!("n={n}: no point inside the tightened boxes");
            };
            for value in cand.values.iter().step_by(3) {
                assert_eq!(*value, milp_exact::number::Rational::from(0_i64), "n={n}");
            }
            assert!(
                matches!(
                    run(&|_| true, &mut clk),
                    clock::Budgeted::Complete(crate::verify::completion_stage::RuleOutcome::None)
                ),
                "n={n}: empty local domain"
            );
        }
    }

    #[test]
    fn pump_propagates_the_first_rounding_before_any_projection() {
        for pairs in [2_usize, 8, 32] {
            // Every x + y == 1 pair sits at (0.5, 0.5), which plain rounding sends to (1, 1).
            let mut b = problem::builder::Builder::new();
            for tag in 0..pairs {
                let x = b.add_binary().expect("x");
                let y = b.add_binary().expect("y");
                b.add_linear(
                    [(x, 1_i64), (y, 1_i64)],
                    problem::scalar::LinearRange::eq(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(tag).expect("tag"),
                    )),
                )
                .expect("pair");
            }
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let rel = milp_core::space::Relaxed::new(vec![0.5; 2 * pairs]);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let found = run_feasibility_pump(
                &km,
                None,
                super::PumpRequest {
                    relaxation: Some(&rel),
                    heur_policy: &policy::HeurPolicy::default(),
                    lp_policy: &policy::LpBridgePolicy::default(),
                    warm_basis: None,
                    lowered: None,
                    cfg: super::PumpConfig::default(),
                },
                None,
                &mut clk,
            )
            .expect("pump ok");
            assert!(found.is_some(), "pairs={pairs}");
            assert_eq!(
                clk.family_count(clock::CounterFamily::Engine),
                0,
                "pairs={pairs}: the first rounding must not need a projection LP"
            );
        }
    }

    #[test]
    fn original_solve_stays_inside_the_search_share() {
        let n = 200_usize;
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        for (tag, window) in cols.windows(3).enumerate() {
            b.add_linear(
                window.iter().map(|&c| (c, 2_i64)),
                problem::scalar::LinearRange::ge(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("cover");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let spent = |rem: Option<u64>| {
            let mut lp = crate::pump_lp::ProjectionLp::new(&km, policy::LpBridgePolicy::default())
                .expect("lp");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let solved =
                super::solve_original_in_search_frame(&mut lp, 10_000, rem, None, &mut clk)
                    .expect("solve");
            (solved, clk.spent_sub_ticks())
        };
        let (solved, full) = spent(None);
        assert!(matches!(solved, clock::Budgeted::Complete(Some(_))));
        let (solved, cut) = spent(Some(full / 8));
        assert!(!solved.is_complete());
        assert!(cut < full / 2);
        assert_eq!(
            spent(Some(0)),
            (clock::Budgeted::Incomplete { partial: None }, 0)
        );

        let clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert_eq!(super::search_remaining(Some((70, 30)), 0, &clk), Some(70));
        assert_eq!(super::search_remaining(None, 0, &clk), None);
    }

    #[test]
    fn a_truncated_projection_ends_the_pump() {
        for n in [60_usize, 240] {
            // An odd cycle of `x + y == 1` rows has no integer point, so no rounding ends the
            // pump; the sliding covers give each projection work to do.
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            let [y0, y1, y2] = [(); 3].map(|()| b.add_binary().expect("y"));
            let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            for window in cols.windows(3) {
                b.add_linear(
                    window.iter().map(|&c| (c, 2_i64)),
                    problem::scalar::LinearRange::ge(3_i64),
                    origin,
                )
                .expect("cover");
            }
            for (u, v) in [(y0, y1), (y1, y2), (y0, y2)] {
                b.add_linear(
                    [(u, 1_i64), (v, 1_i64)],
                    problem::scalar::LinearRange::eq(1_i64),
                    origin,
                )
                .expect("odd cycle");
            }
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let rel = milp_core::space::Relaxed::new(vec![0.5; n + 3]);
            let engine_work = |rounds: u32, cap: policy::DetBudget| {
                let mut heur_policy = policy::HeurPolicy::default();
                heur_policy.dive_and_pump.feasibility_pump_rounds =
                    policy::PositiveCount::const_new(rounds);
                let mut lp_policy = policy::LpBridgePolicy::default();
                lp_policy.node_work_cap = cap;
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let found = run_feasibility_pump(
                    &km,
                    None,
                    super::PumpRequest {
                        relaxation: Some(&rel),
                        heur_policy: &heur_policy,
                        lp_policy: &lp_policy,
                        warm_basis: None,
                        lowered: None,
                        cfg: super::PumpConfig::default().with_frame_budget(Some(
                            clock::DetClock::work_units_to_sub_ticks(262_144),
                        )),
                    },
                    None,
                    &mut clk,
                )
                .expect("pump ok");
                assert!(found.is_none(), "n={n}");
                clk.family_count(clock::CounterFamily::Engine)
            };
            let default_cap = policy::LpBridgePolicy::default().node_work_cap;
            assert!(
                engine_work(8, default_cap) > engine_work(1, default_cap),
                "n={n}: finished projections keep the pump going"
            );
            let tiny = policy::DetBudget::from_sub_ticks(1);
            assert_eq!(engine_work(8, tiny), engine_work(1, tiny), "n={n}");
        }
    }

    #[test]
    fn budget_sweep_never_drops_or_invents_a_pump_point() {
        for prob in [
            budget_contract_tests::pure_integer_problem(),
            budget_contract_tests::mixed_integer_problem(),
        ] {
            let km = model::Model::from_problem(&prob).expect("km");
            let mut setup =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut setup);
            let run = |frame: &mut clock::ClockFrame<'_>, cfg: super::PumpConfig| {
                super::run_feasibility_pump_with_live_lp(
                    &km,
                    Some(&st),
                    super::PumpRequest {
                        relaxation: None,
                        heur_policy: &policy::HeurPolicy::default(),
                        lp_policy: &policy::LpBridgePolicy::default(),
                        warm_basis: None,
                        lowered: None,
                        cfg,
                    },
                    super::PumpSuiteOpts {
                        shared_model: None,
                        root_prop: None,
                        local_boxes: None,
                        defer_completion: false,
                        active_slot: 0,
                    },
                    None,
                    None,
                    frame.clock_mut(),
                )
                .expect("pump")
            };
            budget_contract_tests::check_stop_and_budget_caps(
                &prob,
                |frame| run(frame, super::PumpConfig::default()),
                |frame, budget| {
                    let cfg = super::PumpConfig::default().with_frame_budget(Some(budget));
                    run(frame, cfg)
                },
            );
        }
    }
}
