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

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::{clock, domain, problem, space, util};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::adapter_budget;
use crate::{self as heur, pump_lp, verify, walk_sat};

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

/// The point the pump starts from, or how it ends without one.
fn starting_point(
    solved: clock::Budgeted<Option<Vec<f64>>>,
) -> Result<Vec<f64>, clock::Budgeted<verify::completion_stage::RuleOutcome>> {
    match solved {
        clock::Budgeted::Complete(Some(point))
        | clock::Budgeted::Incomplete {
            partial: Some(Some(point)),
        }
        | clock::Budgeted::Cancelled {
            partial: Some(Some(point)),
        } => Ok(point),
        clock::Budgeted::Complete(None) => Err(clock::Budgeted::Complete(
            verify::completion_stage::RuleOutcome::None,
        )),
        clock::Budgeted::Incomplete { .. } => Err(clock::Budgeted::Incomplete { partial: None }),
        clock::Budgeted::Cancelled { .. } => Err(clock::Budgeted::Cancelled { partial: None }),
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
) -> Result<clock::Budgeted<verify::completion_stage::RuleOutcome>, heur::HeurError> {
    let frame_start = clock.spent_sub_ticks();
    let relaxation = req.relaxation;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    if heur_policy.dive_and_pump.feasibility_pump_enabled == policy::Switch::Off {
        return Ok(clock::Budgeted::Complete(
            verify::completion_stage::RuleOutcome::None,
        ));
    }

    let rule = Some(heur::RuleFamily::FeasibilityPump);
    let comp_target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::FeasibilityPump,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(adapter_budget::cut_short(cancel, None));
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(clock::Budgeted::Complete(
            verify::completion_stage::RuleOutcome::None,
        ));
    }

    let mut trial_trail = if opts.local_boxes.is_some() {
        let Some(fresh) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(clock::Budgeted::Complete(
                verify::completion_stage::RuleOutcome::None,
            ));
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );
        Some(fresh)
    } else {
        None
    };

    // ProjectionLp replaces objectives in place (non-trailed on simplex), so reuse
    // live_lp strictly read-only for its lowered model and warm basis without mutating it.
    let (mut lp_engine, live_basis) = if let Some(live) = live_lp {
        let lowered_arc = req
            .lowered
            .map_or_else(|| Arc::clone(live.lowered()), Arc::clone);
        let engine = pump_lp::ProjectionLp::from_lowered(lowered_arc, *lp_policy);
        let captured = req
            .warm_basis
            .is_none()
            .then(|| live.capture_basis(basis::CaptureWeights::Include));
        (engine, captured)
    } else {
        let engine = match req.lowered {
            Some(lowered) => pump_lp::ProjectionLp::from_lowered(Arc::clone(lowered), *lp_policy),
            None => pump_lp::ProjectionLp::new(km, *lp_policy)?,
        };
        (engine, None)
    };
    // Building the projection LP session sweeps every column, row, and nonzero once
    // (scaling and the crash basis).
    let nrows = km.num_linear().saturating_add(km.num_cardinalities());
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.total_nnz().saturating_add(nrows).saturating_add(ncols))
            .unwrap_or(u64::MAX),
    );
    if opts.active_slot > 0 {
        lp_engine.activate_objective(opts.active_slot)?;
    }
    if let Some(basis_state) = req.warm_basis.or(live_basis.as_ref()) {
        lp_engine.load_basis_or_adapt(basis_state)?;
    }
    let mut tightened = false;
    if opts.local_boxes.is_some()
        && let Some(ref cur_trail) = trial_trail
    {
        for spec in km.columns() {
            if let Some(cbox) = cur_trail.box_of(spec.id) {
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
        }
        clock.record_scan(ncols);
    }
    let proj_pivots = u32::try_from(nrows.saturating_mul(2).max(ncols / 8))
        .unwrap_or(u32::MAX)
        .max(2_000);
    let pivots_cap = lp_policy.max_node_pivots.get().min(proj_pivots);
    let frame_wu = cfg.frame_budget_sub_ticks.map_or_else(
        || clock::DetClock::sub_ticks_to_work_units(lp_policy.node_work_cap.sub_ticks()),
        clock::DetClock::sub_ticks_to_work_units,
    );
    let hint_wu = cfg
        .lp_cost_hint_sub_ticks
        .map_or(0, clock::DetClock::sub_ticks_to_work_units)
        .min((frame_wu / 3).max(16_384));
    let proj_work_wu = (frame_wu / 6).max(16_384).max(hint_wu);
    let proj_work_cap =
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(proj_work_wu))
            .min(lp_policy.node_work_cap.as_cap());
    lp_engine.set_projection_work_cap(proj_work_cap);

    let mixed_split = (!opts.defer_completion)
        .then(|| adapter_budget::split_pump_frame_budget(km, cfg.frame_budget_sub_ticks))
        .flatten();

    let mut init_interrupted = false;
    // The loaded basis is dual feasible for the original objective only, and tightened boxes leave
    // it primal infeasible: restore primal feasibility before the distance objective replaces it.
    if tightened && relaxation.is_some() {
        let search_rem = search_remaining(mixed_split, frame_start, clock);
        let solved =
            solve_original_in_search_frame(&mut lp_engine, pivots_cap, search_rem, cancel, clock)?;
        init_interrupted |= !solved.is_complete();
        if let Err(end) = starting_point(solved) {
            return Ok(end);
        }
    }
    let initial_lp = if let Some(rel) = relaxation {
        let seeded: Vec<f64> = km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        clock.record_scan(seeded.len().max(1));
        seeded
    } else {
        let search_rem = search_remaining(mixed_split, frame_start, clock);
        let solved =
            solve_original_in_search_frame(&mut lp_engine, pivots_cap, search_rem, cancel, clock)?;
        init_interrupted |= !solved.is_complete();
        match starting_point(solved) {
            Ok(point) => point,
            Err(end) => return Ok(end),
        }
    };

    let obj_coeffs = verify::objective_coeffs_f64_at(km, opts.active_slot);
    let obj_i64 = verify::objective_coeffs_i64_at(km, opts.active_slot);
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
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_mul(2)
            .saturating_add(util::sat_u64(ncols.saturating_mul(3))),
    );

    let rounds_limit = heur_policy.dive_and_pump.feasibility_pump_rounds.get();

    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let frame_total_budget = cfg
        .frame_budget_sub_ticks
        .unwrap_or_else(|| lp_policy.node_work_cap.sub_ticks());
    let frame_rem_now =
        frame_total_budget.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
    if frame_rem_now == 0 || clock.is_frame_expired() {
        return Ok(adapter_budget::cut_short(cancel, None));
    }
    let (mut prop, mut trial_trail) = if let Some(pair) =
        verify::completion_stage::setup::try_clone_root_propagation(
            opts.root_prop,
            km,
            opts.local_boxes,
            opts.active_slot,
            clock,
        ) {
        pair
    } else {
        let mut fresh_trail = match trial_trail.take() {
            Some(t) => t,
            None => {
                let Some(fresh) = verify::completion_stage::setup::trail_from_model_and_boxes(
                    km,
                    opts.local_boxes,
                )?
                else {
                    return Ok(clock::Budgeted::Complete(
                        verify::completion_stage::RuleOutcome::None,
                    ));
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, opts.local_boxes),
                );
                fresh
            }
        };
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagator_setup_ops(km, opts.shared_model),
        ) {
            return Ok(adapter_budget::cut_short(cancel, None));
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let level_id = km
            .levels()
            .get(opts.active_slot)
            .map_or(problem::objective::LevelId::new(0), |l| l.id);
        let frame_rem_now =
            frame_total_budget.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
        if frame_rem_now == 0 || clock.is_frame_expired() {
            return Ok(adapter_budget::cut_short(cancel, None));
        }
        let init_prop_cap =
            verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km)
                .min(frame_rem_now)
                .max(1);
        {
            let mut pframe = clock.push_frame_sub_ticks(init_prop_cap);
            let out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            let _ = pframe.finish();
            match out {
                propagation::PropagateOutcome::Consistent { .. } => {}
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(clock::Budgeted::Complete(
                        verify::completion_stage::RuleOutcome::None,
                    ));
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    init_interrupted = true;
                    let Some((rebuilt_prop, rebuilt_trail)) =
                        verify::completion_stage::setup::rebuild_fresh_propagation(
                            km,
                            &km_arc,
                            opts.local_boxes,
                            clock,
                        )?
                    else {
                        return Ok(adapter_budget::cut_short(cancel, None));
                    };
                    fresh_prop = rebuilt_prop;
                    fresh_trail = rebuilt_trail;
                }
            }
        }
        (fresh_prop, fresh_trail)
    };
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let max_prop_sub = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_prop_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 4).clamp(512, 262_144));
    let prop_round_cap = (frame_total_budget / 4)
        .min(max_prop_sub)
        .min(nnz_prop_sub)
        .max(1);

    let seed_lp = initial_lp.clone();
    clock.record_scan(seed_lp.len().max(1));
    let mut cur_lp = initial_lp;
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let has_continuous = verify::has_continuous_columns(km);
    let mut comp_state = repair::PumpCompletionState {
        tried: BTreeSet::new(),
        best_near: None,
    };
    let verify_ctx = repair::PumpVerifyCtx {
        km,
        lp_policy,
        comp_target,
        lp_cost_hint_sub_ticks: cfg.lp_cost_hint_sub_ticks,
        cancel,
    };
    let mut restart_rng =
        clock::DeterministicRng::new(0x4650_3230_5273_7472_u64, 0, 0, clock.worker());

    // Stage 0: BinaryOnly (if problem mixes binaries + general ints); Stage 1: AllIntegers.
    let stages: &[bool] = if has_binaries && has_general_ints {
        &[true, false]
    } else {
        &[false]
    };

    let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let mid_repair_budget_sub =
        clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(16).max(8_192))
            .min((frame_total_budget / 3).max(1));
    let mut mid_repair_spent_sub = 0_u64;
    let mut truncated = false;

    'restarts: for restart in 0..2_u32 {
        if best_cand.is_some()
            || !skeletons.is_empty()
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }
        let frame_rem = cfg
            .frame_budget_sub_ticks
            .map(|total| total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)));
        let search_rem = search_remaining(mixed_split, frame_start, clock);
        if frame_rem == Some(0) || search_rem == Some(0) {
            break;
        }
        if restart > 0 {
            cur_lp = round::perturb_seed_primals(&seed_lp, &trial_trail, km, &mut restart_rng);
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(seed_lp.len().div_ceil(8).max(1)).unwrap_or(1),
            );
        }

        for &binary_only in stages {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let stage_ctx = stage::PumpStageCtx {
                verify_ctx: &verify_ctx,
                st,
                opts: &opts,
                cfg: &cfg,
                obj_i64: &obj_i64,
                obj_coeffs: &obj_coeffs,
                obj_norm,
                level_id,
                has_nonzero_obj,
                has_general_ints,
                has_continuous,
            };
            let stage_budget = stage::PumpStageBudget {
                frame_start,
                frame_total_budget,
                mixed_split,
                pivots_cap,
                rounds_limit,
                prop_round_cap,
                mid_repair_budget_sub,
                nnz: nnz_u64,
            };
            let mut stage_mut = stage::PumpStageMut {
                trial_trail: &mut trial_trail,
                prop: &mut prop,
                lp_engine: &mut lp_engine,
                cur_lp: &mut cur_lp,
                comp_state: &mut comp_state,
                best_cand: &mut best_cand,
                skeletons: &mut skeletons,
                mid_repair_spent_sub: &mut mid_repair_spent_sub,
            };
            match stage::run_pump_stage(
                &stage_ctx,
                &stage_budget,
                &mut stage_mut,
                restart,
                binary_only,
                clock,
            )? {
                stage::StageEnd::Candidate(cand) => {
                    let interrupted =
                        clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);
                    return Ok(verify::completion_stage::RuleOutcome::Candidate(cand)
                        .budgeted(interrupted, cancel));
                }
                stage::StageEnd::TruncatedProjection => {
                    truncated = true;
                    break 'restarts;
                }
                stage::StageEnd::Finished => {}
            }
        }
    }

    // Later rounds stop on these too, so a spent search share shows here whatever ended the loop.
    let mut interrupted = init_interrupted
        || truncated
        || search_remaining(mixed_split, frame_start, clock) == Some(0)
        || cfg
            .frame_budget_sub_ticks
            .is_some_and(|total| total <= clock.spent_sub_ticks().saturating_sub(frame_start));

    if best_cand.is_none()
        && skeletons.is_empty()
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, near_vals)) = comp_state.best_near
    {
        let repair_cap_sub =
            clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(64).max(32_768))
                .min(frame_total_budget.max(1));
        if repair_cap_sub > 0 {
            let mut rframe = clock.push_frame_sub_ticks(repair_cap_sub);
            let repair_out = walk_sat::run_walk_sat_from_seed_in_suite(
                km,
                Some(st),
                near_vals,
                lp_policy,
                walk_sat::WalkSatSuiteOpts {
                    cfg: walk_sat::WalkSatConfig::default()
                        .with_frame_budget(Some(repair_cap_sub))
                        .with_lp_cost_hint(cfg.lp_cost_hint_sub_ticks),
                    local_boxes: opts.local_boxes,
                    defer_completion: opts.defer_completion,
                    active_slot: opts.active_slot,
                    pre_lp_seed: None,
                },
                cancel,
                rframe.clock_mut(),
            )?;
            let _ = rframe.finish();
            match repair_out {
                verify::completion_stage::RuleOutcome::Candidate(cand) => {
                    let interrupted =
                        clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);
                    return Ok(verify::completion_stage::RuleOutcome::Candidate(cand)
                        .budgeted(interrupted, cancel));
                }
                verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                    for skel in list {
                        verify::completion_stage::skeleton::push_unique_skeleton(
                            &mut skeletons,
                            skel,
                            clock,
                        );
                    }
                }
                verify::completion_stage::RuleOutcome::None => {}
            }
        }
    }

    interrupted |= clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);

    Ok(
        verify::completion_stage::RuleOutcome::from_found(best_cand, skeletons)
            .budgeted(interrupted, cancel),
    )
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
