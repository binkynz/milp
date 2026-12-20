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

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::heur::adapter_budget::split_mixed_integer_frame_budget_with_hint;
use crate::heur::{self, adapter, interval_sweep, pump_lp, row_eval, verify, walk_sat};

const PUMP_INITIAL_ALPHA_PPM: u32 = 500;
const PUMP_ALPHA_DECAY_PER_MILLE: u32 = 750;
const PUMP_MIN_PERTURBATION_FLIPS: usize = 10;
const PUMP_MAX_PERTURBATION_FLIPS: usize = 30;
const PUMP_MIN_STALL_ROUNDS_BINARY: u32 = 6;
const PUMP_MIN_STALL_ROUNDS_GENERAL: u32 = 10;

/// Tuning parameters controlling [`run_feasibility_pump`].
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

/// Bundled request parameters for [`run_feasibility_pump`].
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
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs the two-stage Objective Feasibility Pump inside `clock`'s active frame.
pub fn run_feasibility_pump(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: PumpRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = PumpSuiteOpts {
        shared_model: None,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_feasibility_pump_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_feasibility_pump_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: PumpRequest<'_>,
    opts: PumpSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    run_feasibility_pump_with_live_lp(km, st_opt, req, opts, None, cancel, clock)
}

pub(crate) fn run_feasibility_pump_with_live_lp(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: PumpRequest<'_>,
    opts: PumpSuiteOpts<'_>,
    live_lp: Option<&mut session::LpSession>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let frame_start = clock.spent_sub_ticks();
    let relaxation = req.relaxation;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }
    if heur_policy.dive_and_pump.feasibility_pump_enabled == policy::Switch::Off {
        return Ok(verify::RuleOutcome::None);
    }

    let rule = Some(heur::RuleFamily::FeasibilityPump);
    let comp_target = verify::CompletionTarget::new(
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
                return Ok(verify::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::RuleOutcome::None);
    }

    let Some(mut trial_trail) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
        return Ok(verify::RuleOutcome::None);
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, opts.local_boxes),
    );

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
        lp_engine.load_basis_or_adapt(basis_state);
    }
    if opts.local_boxes.is_some() {
        for spec in km.columns() {
            if let Some(cbox) = trial_trail.box_of(spec.id)
                && let Some(fv) = cbox.fixed_value()
            {
                lp_engine.fix_column(spec.id, fv);
            }
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols).unwrap_or(u64::MAX),
        );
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
        .then(|| {
            split_mixed_integer_frame_budget_with_hint(
                km,
                lp_policy,
                cfg.frame_budget_sub_ticks,
                cfg.lp_cost_hint_sub_ticks,
            )
        })
        .flatten();

    let initial_lp = if let Some(rel) = relaxation {
        let seeded: Vec<f64> = km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(seeded.len().max(1)).unwrap_or(u64::MAX),
        );
        seeded
    } else {
        let search_rem = mixed_split.map(|(search_cap, _)| {
            search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if search_rem == Some(0) {
            return Ok(verify::RuleOutcome::None);
        }
        let mut init_frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
        let solved = lp_engine.solve_original(pivots_cap, cancel, init_frame.clock_mut())?;
        let _ = init_frame.finish();
        match solved {
            Some(v) => v,
            None => return Ok(verify::RuleOutcome::None),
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
            .saturating_add(u64::try_from(ncols.saturating_mul(3)).unwrap_or(u64::MAX)),
    );

    let rounds_limit = heur_policy.dive_and_pump.feasibility_pump_rounds.get();

    if !verify::setup_fits_frame(clock, verify::propagator_setup_ops(km, opts.shared_model)) {
        return Ok(verify::RuleOutcome::None);
    }
    let km_arc = verify::shared_or_cloned_model(km, opts.shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let frame_total_budget = cfg
        .frame_budget_sub_ticks
        .unwrap_or_else(|| lp_policy.node_work_cap.sub_ticks());
    let frame_rem_now =
        frame_total_budget.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
    if frame_rem_now == 0 || clock.is_frame_expired() {
        return Ok(verify::RuleOutcome::None);
    }
    let init_prop_cap = verify::initial_propagation_cap_sub_ticks(clock, km)
        .min(frame_rem_now)
        .max(1);
    {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap);
        let out = prop.propagate(&mut trial_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(verify::RuleOutcome::None);
            }
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), opts.local_boxes),
                ) {
                    return Ok(verify::RuleOutcome::None);
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
                    return Ok(verify::RuleOutcome::None);
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, opts.local_boxes),
                );
                trial_trail = fresh;
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, prop.setup_ops());
            }
        }
    }
    let max_prop_sub = clock::DetClock::work_units_to_sub_ticks(262_144);
    let nnz_prop_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 4).clamp(512, 262_144));
    let prop_round_cap = (frame_total_budget / 4)
        .min(max_prop_sub)
        .min(nnz_prop_sub)
        .max(1);

    let seed_lp = initial_lp.clone();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(seed_lp.len().max(1)).unwrap_or(u64::MAX),
    );
    let mut cur_lp = initial_lp;
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let has_continuous = verify::has_continuous_columns(km);
    let mut comp_state = PumpCompletionState {
        tried: BTreeSet::new(),
        best_near: None,
    };
    let verify_ctx = PumpVerifyCtx {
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

    for restart in 0..2_u32 {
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
        let search_rem = mixed_split.map(|(search_cap, _)| {
            search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if frame_rem == Some(0) || search_rem == Some(0) {
            break;
        }
        if restart > 0 {
            cur_lp = perturb_seed_primals(&seed_lp, &trial_trail, km, &mut restart_rng);
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(seed_lp.len().div_ceil(8).max(1)).unwrap_or(1),
            );
        }

        for &binary_only in stages {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let stall_work_budget = if binary_only || !has_general_ints {
                (frame_total_budget / 2).max(1)
            } else {
                (frame_total_budget.saturating_mul(2) / 3).max(1)
            };
            let min_stall_rounds = if binary_only || !has_general_ints {
                PUMP_MIN_STALL_ROUNDS_BINARY
            } else {
                PUMP_MIN_STALL_ROUNDS_GENERAL
            };
            let mut last_dist_improve_sub = clock.spent_sub_ticks();
            let mut last_repair_sub = clock.spent_sub_ticks();
            let mut repair_cooldown_sub = clock::DetClock::work_units_to_sub_ticks(
                nnz_u64.saturating_mul(4).clamp(1_024, 16_384),
            );

            let active_mask: Vec<bool> = km
                .columns()
                .iter()
                .map(|spec| {
                    if binary_only {
                        spec.binary
                    } else {
                        spec.integrality == problem::column::Integrality::Integer
                    }
                })
                .collect();
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(active_mask.len().max(1)).unwrap_or(u64::MAX),
            );

            let stage_mark = lp_engine.mark();
            let mut visited_hashes: Vec<u64> = Vec::new();
            let mut alpha_ppm = if has_nonzero_obj && restart == 0 {
                PUMP_INITIAL_ALPHA_PPM
            } else {
                0
            };
            let mut stall_rounds = 0_u32;
            let mut consecutive_cycles = 0_u32;
            let mut best_dist: Option<f64> = None;
            let mut best_stage_target: Option<(usize, Vec<i64>)> = None;
            let mut rng = clock::DeterministicRng::new(
                0x4650_3230_5075_6d70_u64 ^ u64::from(binary_only) ^ (u64::from(restart) << 8),
                0,
                0,
                clock.worker(),
            );

            let stage_rounds = rounds_limit;

            for round in 0..stage_rounds {
                let search_rem = mixed_split.map(|(search_cap, _)| {
                    search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
                });
                if clock.is_frame_expired()
                    || search_rem == Some(0)
                    || clock::CancelToken::any_cancelled(cancel)
                {
                    break;
                }

                let mut target = vec![0_i64; ncols];
                let mut max_frac_err = 0.0_f64;

                // Dense target fill plus one rounding step per column.
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(ncols.saturating_mul(2).max(1)).unwrap_or(u64::MAX),
                );
                for (c, spec) in km.columns().iter().enumerate() {
                    if spec.integrality != problem::column::Integrality::Integer {
                        continue;
                    }
                    let cbox = trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                        lower: spec.lower,
                        upper: spec.upper,
                        integrality: spec.integrality,
                    });
                    let lp_v = cur_lp.get(c).copied().unwrap_or(0.0);
                    let frac_part = lp_v - lp_v.floor();
                    let rounded = if (stall_rounds > 0 || consecutive_cycles > 0)
                        && frac_part > 1e-4
                        && frac_part < 1.0 - 1e-4
                    {
                        let u = ((rng.next_u64() % 10_000) as f64) / 10_000.0;
                        let up_prob = if frac_part < 0.5 {
                            2.0 * frac_part * frac_part
                        } else {
                            1.0 - 2.0 * (1.0 - frac_part) * (1.0 - frac_part)
                        };
                        let cand = if u < up_prob {
                            lp_v.ceil()
                        } else {
                            lp_v.floor()
                        };
                        verify::round_f64_in_box(cbox.lower, cbox.upper, cand)
                    } else if (frac_part - 0.5).abs() <= 1e-6 {
                        let locks = st.locks.get(spec.id);
                        let cand = if locks.down < locks.up {
                            lp_v.floor()
                        } else if locks.up < locks.down {
                            lp_v.ceil()
                        } else {
                            lp_v
                        };
                        verify::round_f64_in_box(cbox.lower, cbox.upper, cand)
                    } else {
                        verify::round_f64_in_box(cbox.lower, cbox.upper, lp_v)
                    };
                    if active_mask.get(c).copied().unwrap_or(false) {
                        max_frac_err = max_frac_err.max((lp_v - (rounded as f64)).abs());
                    }
                    if let Some(slot_ref) = target.get_mut(c) {
                        *slot_ref = rounded;
                    }
                }

                if round > 0 && max_frac_err > 1e-6 {
                    let mut rp_ctx = PropagatedRoundCtx {
                        km,
                        st,
                        level_id,
                        trial_trail: &mut trial_trail,
                        prop: &mut prop,
                        cur_lp: &cur_lp,
                        active_mask: &active_mask,
                        prop_round_cap,
                    };
                    let _ = round_propagated(&mut rp_ctx, &mut target, clock);
                }

                let mut need_perturb = false;
                let mut round_near: Option<(usize, Vec<i64>)> = None;
                let Some(target_viols) = row_eval::count_widened_row_violations(km, &target, clock)
                else {
                    break;
                };
                if target_viols > 0 {
                    comp_state.record_near(target_viols, &target);
                    round_near = Some((target_viols, target.clone()));
                    if best_stage_target
                        .as_ref()
                        .is_none_or(|(bv, _)| target_viols < *bv)
                    {
                        best_stage_target = Some((target_viols, target.clone()));
                    }
                }
                if target_viols == 0
                    || (max_frac_err <= 1e-6
                        && has_continuous
                        && (!binary_only || !has_general_ints))
                {
                    match try_complete_pump_point(&verify_ctx, &target, &mut comp_state, clock)? {
                        PumpCompletionOutcome::Candidate(cand) => {
                            if !opts.defer_completion && has_continuous {
                                return Ok(verify::RuleOutcome::Candidate(cand));
                            }
                            let better = best_cand
                                .as_ref()
                                .is_none_or(|prev| cand.objective < prev.objective);
                            if better {
                                best_cand = Some(cand);
                            }
                            if max_frac_err <= 1e-6 || alpha_ppm == 0 {
                                break;
                            }
                        }
                        PumpCompletionOutcome::PendingSkeletons(list) => {
                            for skel in list {
                                verify::push_unique_skeleton(&mut skeletons, skel, clock);
                            }
                            if max_frac_err <= 1e-6 || alpha_ppm == 0 {
                                break;
                            }
                        }
                        PumpCompletionOutcome::InfeasibleOrSkipped => {
                            if !opts.defer_completion && has_continuous {
                                need_perturb = true;
                            }
                        }
                        PumpCompletionOutcome::NotTried => {}
                    }
                    if max_frac_err <= 1e-6 && binary_only && !need_perturb {
                        // Stage 0 binaries are already integral, yet did not extend to a full
                        // feasible point; advance to Stage 1 without locking binary fixings.
                        break;
                    }
                }

                // Try coordinate interval repair on close iterates or when DetClock repair cooldown elapses.
                let repair_due = max_frac_err <= 0.25
                    || clock.spent_sub_ticks().saturating_sub(last_repair_sub)
                        >= repair_cooldown_sub;
                if !binary_only
                    && target_viols > 0
                    && best_cand.is_none()
                    && skeletons.is_empty()
                    && repair_due
                {
                    let mut repaired = target.clone();
                    let r_rem = mixed_split.map(|(search_cap, _)| {
                        search_cap
                            .saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
                    });
                    let mut repaired_sat = false;
                    if r_rem != Some(0) && !clock.is_frame_expired() {
                        let sweep_t0 = clock.spent_sub_ticks();
                        let sweep_est = clock::DetClock::work_units_to_sub_ticks(
                            nnz.saturating_mul(2).max(1_024),
                        );
                        let fixed_sweep_cap = (frame_total_budget / 8)
                            .max(sweep_est.min(frame_total_budget / 4))
                            .max(1);
                        let sweep_cap = r_rem
                            .map_or(fixed_sweep_cap, |sr| fixed_sweep_cap.min(sr))
                            .max(1);
                        let mut rframe = clock.push_frame_sub_ticks(sweep_cap);
                        if let Some(mut inc) =
                            row_eval::IncrementalRows::from_model_widened_continuous(
                                km,
                                &repaired,
                                &mut rframe,
                            )
                        {
                            let _ = interval_sweep::sweep_in_place(
                                km,
                                trial_trail.boxes(),
                                &mut repaired,
                                &mut inc,
                                &obj_i64,
                                1,
                                &mut rframe,
                            );
                            if !inc.is_all_satisfied() {
                                quick_violated_local_repair(
                                    km,
                                    trial_trail.boxes(),
                                    &mut repaired,
                                    &mut inc,
                                    &obj_i64,
                                    &mut rframe,
                                );
                            }
                            repaired_sat = inc.is_all_satisfied();
                            let viol = inc.total_violated();
                            comp_state.record_near(viol, &repaired);
                            if viol > 0 {
                                round_near = Some((viol, repaired.clone()));
                            }
                            if best_stage_target.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                                best_stage_target = Some((viol, repaired.clone()));
                            }
                        }
                        let _ = rframe.finish();
                        let sweep_spent = clock.spent_sub_ticks().saturating_sub(sweep_t0);
                        repair_cooldown_sub = sweep_spent.saturating_mul(4).max(1);
                        last_repair_sub = clock.spent_sub_ticks();
                        if clock.is_frame_expired() {
                            break;
                        }
                    }
                    if !clock.is_frame_expired() && (repaired_sat || has_continuous) {
                        match try_complete_pump_point(
                            &verify_ctx,
                            &repaired,
                            &mut comp_state,
                            clock,
                        )? {
                            PumpCompletionOutcome::Candidate(cand) => {
                                if !opts.defer_completion && has_continuous {
                                    return Ok(verify::RuleOutcome::Candidate(cand));
                                }
                                let better = best_cand
                                    .as_ref()
                                    .is_none_or(|prev| cand.objective < prev.objective);
                                if better {
                                    best_cand = Some(cand);
                                }
                                if alpha_ppm == 0 {
                                    break;
                                }
                            }
                            PumpCompletionOutcome::PendingSkeletons(list) => {
                                for skel in list {
                                    verify::push_unique_skeleton(&mut skeletons, skel, clock);
                                }
                                if alpha_ppm == 0 {
                                    break;
                                }
                            }
                            PumpCompletionOutcome::InfeasibleOrSkipped => {
                                if !opts.defer_completion && has_continuous {
                                    need_perturb = true;
                                }
                            }
                            PumpCompletionOutcome::NotTried => {}
                        }
                    }
                }

                let proj_rem = mixed_split.map(|(search_cap, _)| {
                    search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
                });
                if clock.is_frame_expired()
                    || proj_rem == Some(0)
                    || clock::CancelToken::any_cancelled(cancel)
                {
                    break;
                }

                // Detect cycles cleanly via sorted hash set; try DetClock-bounded mid-pump jump escape
                // before perturbing non-zero deviation active columns.
                let h = hash_int_vector(&target, &active_mask);
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(active_mask.len().div_ceil(16).max(1)).unwrap_or(1),
                );
                let cycled = visited_hashes.binary_search(&h).is_ok();
                let rem_mid_repair = mid_repair_budget_sub.saturating_sub(mid_repair_spent_sub);
                if (alpha_ppm == 0 || stall_rounds > 0)
                    && cycled
                    && rem_mid_repair > 0
                    && !clock.is_frame_expired()
                    && !clock::CancelToken::any_cancelled(cancel)
                {
                    let mut mid_seed = round_near.take().or_else(|| {
                        best_stage_target
                            .as_ref()
                            .filter(|(bv, _)| *bv > 0)
                            .cloned()
                    });
                    if mid_seed.is_none() && !clock.is_frame_expired() {
                        let eval_cap = (frame_total_budget / 16).max(1);
                        let mut eframe = clock.push_frame_sub_ticks(eval_cap);
                        if let Some(inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                            km,
                            &target,
                            &mut eframe,
                        ) {
                            let v = inc.total_violated();
                            if v > 0 {
                                mid_seed = Some((v, target.clone()));
                            }
                        }
                        let _ = eframe.finish();
                    }
                    if let Some((_, seed_vals)) = mid_seed {
                        let mid_cap = mixed_split.map_or(rem_mid_repair, |(sc, _)| {
                            let search_rem = sc.saturating_sub(
                                clock.spent_sub_ticks().saturating_sub(frame_start),
                            );
                            rem_mid_repair.min(search_rem)
                        });
                        if mid_cap > 0 && !clock.is_frame_expired() {
                            let mid_t0 = clock.spent_sub_ticks();
                            let mut mid_frame = clock.push_frame_sub_ticks(mid_cap);
                            let mid_out = walk_sat::run_walk_sat_from_seed_in_suite(
                                km,
                                Some(st),
                                seed_vals,
                                lp_policy,
                                walk_sat::WalkSatSuiteOpts {
                                    cfg: walk_sat::WalkSatConfig::default()
                                        .with_frame_budget(Some(mid_cap))
                                        .with_lp_cost_hint(cfg.lp_cost_hint_sub_ticks),
                                    local_boxes: opts.local_boxes,
                                    defer_completion: opts.defer_completion,
                                    active_slot: opts.active_slot,
                                    pre_lp_seed: None,
                                },
                                cancel,
                                mid_frame.clock_mut(),
                            )?;
                            let _ = mid_frame.finish();
                            mid_repair_spent_sub = mid_repair_spent_sub
                                .saturating_add(clock.spent_sub_ticks().saturating_sub(mid_t0));
                            match mid_out {
                                verify::RuleOutcome::Candidate(cand) => {
                                    return Ok(verify::RuleOutcome::Candidate(cand));
                                }
                                verify::RuleOutcome::PendingSkeletons(list) => {
                                    for skel in list {
                                        verify::push_unique_skeleton(&mut skeletons, skel, clock);
                                    }
                                    if !skeletons.is_empty() {
                                        break;
                                    }
                                }
                                verify::RuleOutcome::None => {}
                            }
                        }
                    }
                }
                if need_perturb || cycled {
                    if let Err(pos) = visited_hashes.binary_search(&h) {
                        visited_hashes.insert(pos, h);
                    }
                    consecutive_cycles = consecutive_cycles.saturating_add(1);
                    let full_restart = consecutive_cycles >= 3;
                    let mut perturb = PerturbContext {
                        km,
                        trial_trail: &trial_trail,
                        cur_lp: &cur_lp,
                        active_mask: &active_mask,
                        min_flips: PUMP_MIN_PERTURBATION_FLIPS,
                        max_flips: PUMP_MAX_PERTURBATION_FLIPS,
                        full_restart,
                        target: &mut target,
                        rng: &mut rng,
                    };
                    perturb_cycling_target(&mut perturb, clock);
                    if full_restart {
                        consecutive_cycles = 0;
                        best_dist = None;
                    } else if need_perturb {
                        best_dist = None;
                    }
                } else {
                    consecutive_cycles = 0;
                    if let Err(pos) = visited_hashes.binary_search(&h) {
                        visited_hashes.insert(pos, h);
                    }
                }

                let proj_ctx = ProjectionStep {
                    km,
                    st,
                    target: &target,
                    prev_lp: &cur_lp,
                    active_mask: &active_mask,
                    alpha_ppm,
                    obj_coeffs: &obj_coeffs,
                    obj_norm,
                    pivots_cap,
                };
                let mut proj_frame = clock.push_frame_sub_ticks(proj_rem.unwrap_or(u64::MAX / 4));
                let next_lp_opt =
                    run_projection_step(&mut lp_engine, proj_ctx, cancel, proj_frame.clock_mut())?;
                let _ = proj_frame.finish();
                let Some(next_lp) = next_lp_opt else {
                    if clock.is_frame_expired()
                        || proj_rem == Some(0)
                        || clock::CancelToken::any_cancelled(cancel)
                    {
                        break;
                    }
                    stall_rounds = stall_rounds.saturating_add(1);
                    alpha_ppm = next_alpha_ppm(alpha_ppm, stall_rounds, PUMP_ALPHA_DECAY_PER_MILLE);
                    if alpha_ppm == 0
                        && stall_rounds >= min_stall_rounds
                        && clock
                            .spent_sub_ticks()
                            .saturating_sub(last_dist_improve_sub)
                            >= stall_work_budget
                    {
                        break;
                    }
                    let mut perturb = PerturbContext {
                        km,
                        trial_trail: &trial_trail,
                        cur_lp: &cur_lp,
                        active_mask: &active_mask,
                        min_flips: PUMP_MIN_PERTURBATION_FLIPS,
                        max_flips: PUMP_MAX_PERTURBATION_FLIPS,
                        full_restart: false,
                        target: &mut target,
                        rng: &mut rng,
                    };
                    perturb_cycling_target(&mut perturb, clock);
                    continue;
                };

                let dist: f64 = km
                    .columns()
                    .iter()
                    .enumerate()
                    .filter(|(c, _)| active_mask.get(*c).copied().unwrap_or(false))
                    .map(|(c, _)| {
                        let lv = next_lp.get(c).copied().unwrap_or(0.0);
                        let tv = target.get(c).copied().unwrap_or(0) as f64;
                        (lv - tv).abs()
                    })
                    .sum();
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(active_mask.len().div_ceil(8).max(1)).unwrap_or(1),
                );
                if best_dist.is_none_or(|b| dist < b * 0.9) {
                    best_dist = Some(dist);
                    stall_rounds = 0;
                    consecutive_cycles = 0;
                    last_dist_improve_sub = clock.spent_sub_ticks();
                } else {
                    stall_rounds = stall_rounds.saturating_add(1);
                }
                alpha_ppm = next_alpha_ppm(alpha_ppm, stall_rounds, PUMP_ALPHA_DECAY_PER_MILLE);
                cur_lp = next_lp;
                if alpha_ppm == 0
                    && stall_rounds >= min_stall_rounds
                    && clock
                        .spent_sub_ticks()
                        .saturating_sub(last_dist_improve_sub)
                        >= stall_work_budget
                {
                    break;
                }
            }

            if !binary_only
                && best_cand.is_none()
                && skeletons.is_empty()
                && !clock.is_frame_expired()
                && let Some((_, mut fallback)) = best_stage_target
            {
                let sweep_rem = mixed_split.and_then(|(_, reserve)| {
                    cfg.frame_budget_sub_ticks.map(|total| {
                        total
                            .saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
                            .saturating_sub(reserve)
                    })
                });
                let mut fallback_sat = false;
                if sweep_rem != Some(0) {
                    let mut fframe = clock.push_frame_sub_ticks(sweep_rem.unwrap_or(u64::MAX / 4));
                    if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                        km,
                        &fallback,
                        &mut fframe,
                    ) {
                        let _ = interval_sweep::sweep_in_place(
                            km,
                            trial_trail.boxes(),
                            &mut fallback,
                            &mut inc,
                            &obj_i64,
                            3,
                            &mut fframe,
                        );
                        if !inc.is_all_satisfied() {
                            quick_violated_local_repair(
                                km,
                                trial_trail.boxes(),
                                &mut fallback,
                                &mut inc,
                                &obj_i64,
                                &mut fframe,
                            );
                        }
                        fallback_sat = inc.is_all_satisfied();
                        comp_state.record_near(inc.total_violated(), &fallback);
                    }
                    let _ = fframe.finish();
                }
                if !clock.is_frame_expired() && (fallback_sat || has_continuous) {
                    match try_complete_pump_point(&verify_ctx, &fallback, &mut comp_state, clock)? {
                        PumpCompletionOutcome::Candidate(cand) => {
                            if !opts.defer_completion && has_continuous {
                                return Ok(verify::RuleOutcome::Candidate(cand));
                            }
                            best_cand = Some(cand);
                        }
                        PumpCompletionOutcome::PendingSkeletons(list) => {
                            for skel in list {
                                verify::push_unique_skeleton(&mut skeletons, skel, clock);
                            }
                        }
                        PumpCompletionOutcome::InfeasibleOrSkipped
                        | PumpCompletionOutcome::NotTried => {}
                    }
                }
            }

            lp_engine.undo(stage_mark)?;
        }
    }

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
                verify::RuleOutcome::Candidate(cand) => {
                    return Ok(verify::RuleOutcome::Candidate(cand));
                }
                verify::RuleOutcome::PendingSkeletons(list) => {
                    for skel in list {
                        verify::push_unique_skeleton(&mut skeletons, skel, clock);
                    }
                }
                verify::RuleOutcome::None => {}
            }
        }
    }

    if let Some(cand) = best_cand {
        Ok(verify::RuleOutcome::Candidate(cand))
    } else if !skeletons.is_empty() {
        Ok(verify::RuleOutcome::PendingSkeletons(skeletons))
    } else {
        Ok(verify::RuleOutcome::None)
    }
}

struct PumpCompletionState {
    tried: BTreeSet<u64>,
    best_near: Option<(usize, Vec<i64>)>,
}

impl PumpCompletionState {
    fn record_near(&mut self, viol: usize, vals: &[i64]) {
        if viol > 0 && self.best_near.as_ref().is_none_or(|(bv, _)| viol < *bv) {
            self.best_near = Some((viol, vals.to_vec()));
        }
    }
}

struct PumpVerifyCtx<'a> {
    km: &'a model::Model,
    lp_policy: &'a policy::LpBridgePolicy,
    comp_target: verify::CompletionTarget,
    lp_cost_hint_sub_ticks: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}

fn pump_completion_cap_sub(
    nnz: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    adapter::inline_completion_cap_sub(nnz, nnz, policy_cap_sub, lp_cost_hint_sub_ticks)
}

enum PumpCompletionOutcome {
    Candidate(heur::PrimalCandidate),
    PendingSkeletons(Vec<verify::PendingSkeleton>),
    InfeasibleOrSkipped,
    NotTried,
}

fn try_complete_pump_point(
    ctx: &PumpVerifyCtx<'_>,
    vals: &[i64],
    state: &mut PumpCompletionState,
    clock: &mut clock::DetClock,
) -> Result<PumpCompletionOutcome, heur::HeurError> {
    if !verify::pure_integer_rows_satisfied(ctx.km, vals, clock) {
        return Ok(PumpCompletionOutcome::NotTried);
    }
    if !verify::has_continuous_columns(ctx.km) || ctx.comp_target.defer_completion {
        return Ok(
            match verify::complete_or_defer_i64(
                ctx.km,
                vals,
                ctx.lp_policy,
                ctx.comp_target,
                ctx.cancel,
                clock,
            )? {
                verify::RuleOutcome::Candidate(cand) => PumpCompletionOutcome::Candidate(cand),
                verify::RuleOutcome::PendingSkeletons(list) => {
                    PumpCompletionOutcome::PendingSkeletons(list)
                }
                verify::RuleOutcome::None => PumpCompletionOutcome::InfeasibleOrSkipped,
            },
        );
    }

    let skel_hash = verify::hash_int_columns(ctx.km, vals);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    if state.tried.contains(&skel_hash) {
        return Ok(PumpCompletionOutcome::InfeasibleOrSkipped);
    }
    if clock.is_frame_expired() {
        return Ok(PumpCompletionOutcome::NotTried);
    }

    let skel_sub = pump_completion_cap_sub(
        ctx.km.total_nnz(),
        ctx.lp_policy.node_work_cap.sub_ticks(),
        ctx.lp_cost_hint_sub_ticks,
    );

    let mut comp_frame = clock.push_frame_sub_ticks(skel_sub);
    let res = verify::complete_and_verify_target(
        ctx.km,
        vals,
        ctx.lp_policy,
        verify::CompletionTarget {
            defer_completion: false,
            work_cap_override_sub_ticks: Some(skel_sub),
            ..ctx.comp_target
        },
        ctx.cancel,
        comp_frame.clock_mut(),
    );
    let _ = comp_frame.finish();

    match res? {
        Some(cand) => Ok(PumpCompletionOutcome::Candidate(cand)),
        None => {
            state.tried.insert(skel_hash);
            Ok(PumpCompletionOutcome::InfeasibleOrSkipped)
        }
    }
}

fn quick_violated_local_repair(
    km: &model::Model,
    boxes: &[trail::ColBox],
    vals: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    frame: &mut clock::ClockFrame<'_>,
) {
    let mut sideways_used: BTreeSet<usize> = BTreeSet::new();
    let mut cand_cols: Vec<usize> = Vec::new();
    let mut step_cands: Vec<i64> = Vec::new();

    while !frame.is_expired() && !inc.is_all_satisfied() {
        cand_cols.clear();
        let mut scan_ops = 0_usize;
        for &r in inc.violated_linear_rows() {
            if frame.is_expired() {
                break;
            }
            let terms = km.linear_terms(r);
            scan_ops = scan_ops.saturating_add(terms.len());
            if scan_ops >= 64 {
                frame.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
                );
                scan_ops = 0;
            }
            for t in terms {
                cand_cols.push(t.column.slot());
            }
        }
        for &ind_slot in inc.violated_indicator_rows() {
            if frame.is_expired() {
                break;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                cand_cols.push(ind.literal.slot());
            }
            let terms = km.indicator_terms(ind_slot);
            scan_ops = scan_ops.saturating_add(terms.len().saturating_add(1));
            if scan_ops >= 64 {
                frame.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
                );
                scan_ops = 0;
            }
            for t in terms {
                cand_cols.push(t.column.slot());
            }
        }
        for &card_slot in inc.violated_cardinality_rows() {
            if frame.is_expired() {
                break;
            }
            let ccols = km.cardinality_columns(card_slot);
            scan_ops = scan_ops.saturating_add(ccols.len());
            if scan_ops >= 64 {
                frame.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
                );
                scan_ops = 0;
            }
            for c in ccols {
                cand_cols.push(c.slot());
            }
        }
        if scan_ops > 0 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
            );
        }
        if cand_cols.is_empty() || frame.is_expired() {
            break;
        }
        cand_cols.sort_unstable();
        cand_cols.dedup();

        let mut best_improving: Option<(i128, i128, usize, i64)> = None;
        let mut best_sideways: Option<(i128, usize, i64)> = None;

        for &col in &cand_cols {
            if frame.is_expired() {
                break;
            }
            let Some(spec) = km.columns().get(col) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(cbox) = boxes.get(col) else {
                continue;
            };
            let (blo, bhi) = verify::box_bounds_i64(cbox);
            if blo >= bhi {
                continue;
            }
            let cur_v = vals.get(col).copied().unwrap_or(0);
            frame.record(clock::CounterFamily::Polish, 1);

            step_cands.clear();
            for raw in [
                blo,
                bhi,
                cur_v.saturating_sub(1),
                cur_v.saturating_add(1),
                0,
            ] {
                let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, raw);
                if clamped != cur_v && !step_cands.contains(&clamped) {
                    step_cands.push(clamped);
                }
            }
            if let Some((ilo, ihi)) =
                interval_sweep::feasible_linear_interval_for_col(km, col, cur_v, cbox, inc, frame)
            {
                let obj_c = obj_coeffs.get(col).copied().unwrap_or(0);
                let preferred = if obj_c > 0 {
                    ilo
                } else if obj_c < 0 {
                    ihi
                } else if cur_v < ilo {
                    ilo
                } else if cur_v > ihi {
                    ihi
                } else {
                    cur_v
                };
                for v in [preferred, ilo, ihi] {
                    let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, v);
                    if clamped != cur_v && !step_cands.contains(&clamped) {
                        step_cands.push(clamped);
                    }
                }
            } else {
                for entry in km.col_linear_entries(spec.id) {
                    if frame.is_expired() {
                        break;
                    }
                    frame.record(clock::CounterFamily::Scan, 1);
                    let Some(act) = inc.linear_activity(entry.row_slot) else {
                        continue;
                    };
                    let a = i128::from(entry.coeff);
                    if a == 0 {
                        continue;
                    }
                    let (r_lo, r_hi) = inc.linear_range(entry.row_slot);
                    for rhs in [r_lo, r_hi].into_iter().flatten() {
                        let slack = rhs - act;
                        let step_floor = slack.div_euclid(a);
                        let step_ceil = if slack % a == 0 {
                            step_floor
                        } else {
                            step_floor + if (slack > 0) == (a > 0) { 1 } else { 0 }
                        };
                        for delta in [step_floor, step_ceil] {
                            if let Ok(d_i64) = i64::try_from(delta) {
                                let clamped = verify::clamp_i64_to_box(
                                    cbox.lower,
                                    cbox.upper,
                                    cur_v.saturating_add(d_i64),
                                );
                                if clamped != cur_v && !step_cands.contains(&clamped) {
                                    step_cands.push(clamped);
                                }
                            }
                        }
                    }
                }
            }

            let deg_work =
                u64::try_from(km.col_linear_entries(spec.id).len().div_ceil(4).max(1)).unwrap_or(1);
            for &cand in &step_cands {
                if frame.is_expired() {
                    break;
                }
                frame.record(clock::CounterFamily::Polish, deg_work);
                let dv = inc.delta_weighted_violation(km, col, cur_v, cand, &[]);
                let do_cost =
                    row_eval::IncrementalRows::delta_objective(obj_coeffs, col, cur_v, cand);
                if dv < 0 {
                    let score = (-dv, -do_cost);
                    let take = best_improving.is_none_or(|(bv, bo, bc, _)| {
                        score > (bv, bo) || (score == (bv, bo) && col < bc)
                    });
                    if take {
                        best_improving = Some((score.0, score.1, col, cand));
                    }
                } else if dv == 0 && !sideways_used.contains(&col) {
                    let take = best_sideways
                        .is_none_or(|(bo, bc, _)| -do_cost > bo || (-do_cost == bo && col < bc));
                    if take {
                        best_sideways = Some((-do_cost, col, cand));
                    }
                }
            }
        }

        if frame.is_expired() {
            break;
        }

        let chosen = if let Some((_, _, col, next_v)) = best_improving {
            Some((col, next_v, false))
        } else if let Some((_, col, next_v)) = best_sideways {
            Some((col, next_v, true))
        } else {
            None
        };

        let Some((col, next_v, is_sideways)) = chosen else {
            break;
        };
        if is_sideways {
            let _ = sideways_used.insert(col);
        }
        let cur_v = vals.get(col).copied().unwrap_or(0);
        if let Some(slot_ref) = vals.get_mut(col) {
            *slot_ref = next_v;
        }
        inc.update_column(km, col, cur_v, next_v, vals, frame);
    }
}

struct PropagatedRoundCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    trial_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    cur_lp: &'a [f64],
    active_mask: &'a [bool],
    prop_round_cap: u64,
}

fn round_propagated(
    ctx: &mut PropagatedRoundCtx<'_>,
    target: &mut [i64],
    clock: &mut clock::DetClock,
) -> bool {
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer
            || !ctx.active_mask.get(c).copied().unwrap_or(false)
        {
            continue;
        }
        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(0.0);
        let frac = if lp_v.is_finite() {
            (lp_v - lp_v.round()).abs()
        } else {
            0.5
        };
        if frac > 1e-4 {
            order.push((frac, c));
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );
    if order.is_empty() {
        return true;
    }

    let log_n = usize::try_from(order.len().ilog2().max(1)).unwrap_or(1);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(order.len().saturating_mul(log_n).div_ceil(8).max(1)).unwrap_or(1),
    );
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let round_t_mark = ctx.trial_trail.mark();
    let round_p_mark = ctx.prop.mark();
    let mut pframe = clock.push_frame_sub_ticks(ctx.prop_round_cap);
    let mut prop_kept_active = true;

    for &(_, c) in &order {
        if pframe.is_expired() {
            break;
        }
        let Some(spec) = ctx.km.columns().get(c) else {
            continue;
        };
        let Some(cbox) = ctx.trial_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            continue;
        }
        if lo == hi {
            if let Some(cell) = target.get_mut(c) {
                *cell = lo;
            }
            continue;
        }
        let cand_val = target.get(c).copied().unwrap_or(lo).clamp(lo, hi);
        let step_t_mark = ctx.trial_trail.mark();
        let step_p_mark = ctx.prop.mark();
        let lo_res = ctx
            .trial_trail
            .push_decision(trail::Literal::lower(spec.id, cand_val));
        let hi_res = ctx.trial_trail.propagate(
            trail::Literal::upper(spec.id, cand_val),
            trail::TrailReason::Decision,
        );
        let consistent = lo_res != Ok(trail::TightenOutcome::Conflict)
            && hi_res != Ok(trail::TightenOutcome::Conflict)
            && match ctx.prop.propagate(
                ctx.trial_trail,
                ctx.st,
                ctx.level_id,
                None,
                pframe.clock_mut(),
            ) {
                propagation::PropagateOutcome::Consistent { .. } => true,
                propagation::PropagateOutcome::Conflict { .. } => false,
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    prop_kept_active = false;
                    ctx.trial_trail.rollback_to(step_t_mark);
                    ctx.prop.rollback_to(step_p_mark);
                    break;
                }
            };
        if consistent {
            if let Some(cell) = target.get_mut(c) {
                *cell = cand_val;
            }
            continue;
        }

        ctx.trial_trail.rollback_to(step_t_mark);
        ctx.prop.rollback_to(step_p_mark);

        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(cand_val as f64);
        let alt_val = if lp_v >= cand_val as f64 {
            cand_val.saturating_add(1)
        } else {
            cand_val.saturating_sub(1)
        }
        .clamp(lo, hi);
        let alt_val = if alt_val == cand_val {
            if cand_val > lo {
                cand_val.saturating_sub(1)
            } else {
                cand_val.saturating_add(1)
            }
            .clamp(lo, hi)
        } else {
            alt_val
        };
        if alt_val == cand_val {
            continue;
        }

        let alt_t_mark = ctx.trial_trail.mark();
        let alt_p_mark = ctx.prop.mark();
        let alt_lo = ctx
            .trial_trail
            .push_decision(trail::Literal::lower(spec.id, alt_val));
        let alt_hi = ctx.trial_trail.propagate(
            trail::Literal::upper(spec.id, alt_val),
            trail::TrailReason::Decision,
        );
        let alt_ok = alt_lo != Ok(trail::TightenOutcome::Conflict)
            && alt_hi != Ok(trail::TightenOutcome::Conflict)
            && match ctx.prop.propagate(
                ctx.trial_trail,
                ctx.st,
                ctx.level_id,
                None,
                pframe.clock_mut(),
            ) {
                propagation::PropagateOutcome::Consistent { .. } => true,
                propagation::PropagateOutcome::Conflict { .. } => false,
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    prop_kept_active = false;
                    false
                }
            };
        if alt_ok {
            if let Some(cell) = target.get_mut(c) {
                *cell = alt_val;
            }
        } else {
            ctx.trial_trail.rollback_to(alt_t_mark);
            ctx.prop.rollback_to(alt_p_mark);
            if !prop_kept_active {
                break;
            }
        }
    }

    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer
            || !ctx.active_mask.get(c).copied().unwrap_or(false)
        {
            continue;
        }
        if let Some(cbox) = ctx.trial_trail.box_of(spec.id)
            && let Some(fixed) = cbox.fixed_value()
            && let Some(cell) = target.get_mut(c)
        {
            *cell = fixed;
        }
    }
    pframe.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );

    let _ = pframe.finish();
    ctx.trial_trail.rollback_to(round_t_mark);
    ctx.prop.rollback_to(round_p_mark);

    prop_kept_active
}

struct ProjectionStep<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    target: &'a [i64],
    prev_lp: &'a [f64],
    active_mask: &'a [bool],
    alpha_ppm: u32,
    obj_coeffs: &'a [f64],
    obj_norm: f64,
    pivots_cap: u32,
}

fn run_projection_step(
    lp: &mut pump_lp::ProjectionLp,
    step: ProjectionStep<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<f64>>, heur::HeurError> {
    lp.solve_projection(
        pump_lp::ProjectionObjective {
            km: step.km,
            target: step.target,
            prev_lp: step.prev_lp,
            active_mask: step.active_mask,
            locks: Some(&step.st.locks),
            alpha_ppm: step.alpha_ppm,
            obj_coeffs: step.obj_coeffs,
            obj_norm: step.obj_norm,
        },
        step.pivots_cap,
        cancel,
        clock,
    )
}

struct PerturbContext<'a> {
    km: &'a model::Model,
    trial_trail: &'a trail::Trail,
    cur_lp: &'a [f64],
    active_mask: &'a [bool],
    min_flips: usize,
    max_flips: usize,
    full_restart: bool,
    target: &'a mut [i64],
    rng: &'a mut clock::DeterministicRng,
}

fn shifted_neighbor_value(
    lo: domain::Endpoint,
    hi: domain::Endpoint,
    cur_t: i64,
    lp_v: f64,
) -> i64 {
    let raw_next = if lp_v > (cur_t as f64) + 1e-6 {
        cur_t.saturating_add(1)
    } else if lp_v < (cur_t as f64) - 1e-6 {
        cur_t.saturating_sub(1)
    } else {
        match (lo.finite(), hi.finite()) {
            (Some(l), Some(h)) if (cur_t - l) >= (h - cur_t) && cur_t > l => {
                cur_t.saturating_sub(1)
            }
            (_, Some(h)) if cur_t < h => cur_t.saturating_add(1),
            _ => cur_t.saturating_sub(1),
        }
    };
    verify::clamp_i64_to_box(lo, hi, raw_next)
}

fn perturb_cycling_target(ctx: &mut PerturbContext<'_>, clock: &mut clock::DetClock) {
    if ctx.full_restart {
        let mut changed = false;
        for (c, spec) in ctx.km.columns().iter().enumerate() {
            if !ctx.active_mask.get(c).copied().unwrap_or(false) {
                continue;
            }
            let cbox = ctx.trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            if cbox.fixed_value().is_some() {
                continue;
            }
            clock.record(clock::CounterFamily::Polish, 1);
            let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(0.0);
            let cur_t = ctx.target.get(c).copied().unwrap_or(0);
            let p_shift = ((lp_v - (cur_t as f64)).abs() + 0.03).clamp(0.03, 1.0);
            let u = ((ctx.rng.next_u64() % 10_000) as f64) / 10_000.0;
            if u < p_shift {
                let next = shifted_neighbor_value(cbox.lower, cbox.upper, cur_t, lp_v);
                if next != cur_t
                    && let Some(slot_ref) = ctx.target.get_mut(c)
                {
                    *slot_ref = next;
                    changed = true;
                }
            }
        }
        if changed {
            return;
        }
    }

    let mut ranked: Vec<(f64, usize)> = Vec::new();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if !ctx.active_mask.get(c).copied().unwrap_or(false) {
            continue;
        }
        let cbox = ctx.trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        });
        if cbox.fixed_value().is_some() {
            continue;
        }
        clock.record(clock::CounterFamily::Polish, 1);
        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(0.0);
        let t_v = ctx.target.get(c).copied().unwrap_or(0);
        let dev = (lp_v - (t_v as f64)).abs();
        // Guard against random flipping of already-integral coordinates unless no fractional deviates remain.
        if dev > 1e-6 {
            let jitter = ((ctx.rng.next_u64() % 1_000) as f64) * 1e-4;
            ranked.push((-(dev + jitter), c));
        }
    }

    if ranked.is_empty() {
        for (c, spec) in ctx.km.columns().iter().enumerate() {
            if !ctx.active_mask.get(c).copied().unwrap_or(false) {
                continue;
            }
            let cbox = ctx.trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            if cbox.fixed_value().is_some() {
                continue;
            }
            let jitter = ((ctx.rng.next_u64() % 1_000) as f64) * 1e-4;
            ranked.push((-(1.0 + jitter), c));
        }
    }

    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let span = ctx
        .max_flips
        .saturating_sub(ctx.min_flips)
        .saturating_add(1)
        .max(1);
    let target_flips = ctx.min_flips.saturating_add(
        usize::try_from(ctx.rng.next_u64() % u64::try_from(span).unwrap_or(1)).unwrap_or(0),
    );
    let flips = target_flips.max(ranked.len() / 8).min(ranked.len());

    for &(_, c) in ranked.iter().take(flips) {
        let Some(spec) = ctx.km.columns().get(c) else {
            continue;
        };
        let cbox = ctx.trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        });
        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(0.0);
        let cur_t = ctx.target.get(c).copied().unwrap_or(0);
        let clamped = shifted_neighbor_value(cbox.lower, cbox.upper, cur_t, lp_v);
        if let Some(slot_ref) = ctx.target.get_mut(c) {
            *slot_ref = clamped;
        }
    }
}

fn next_alpha_ppm(alpha_ppm: u32, stall_rounds: u32, decay_per_mille: u32) -> u32 {
    if alpha_ppm == 0 || stall_rounds >= 6 {
        return 0;
    }
    let next = alpha_ppm.saturating_mul(decay_per_mille) / 1_000;
    if next < 10 { 0 } else { next }
}

fn perturb_seed_primals(
    base: &[f64],
    trial_trail: &trail::Trail,
    km: &model::Model,
    rng: &mut clock::DeterministicRng,
) -> Vec<f64> {
    base.iter()
        .enumerate()
        .map(|(slot, &v)| {
            if !v.is_finite() {
                return v;
            }
            let Some(spec) = km.columns().get(slot) else {
                return v;
            };
            if spec.integrality != problem::column::Integrality::Integer {
                return v;
            }
            let cbox = trial_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            if cbox.fixed_value().is_some() {
                return v;
            }
            let draw = (rng.next_bounded(101) as f64) / 100.0;
            match (cbox.lower.finite(), cbox.upper.finite()) {
                (Some(lo), Some(hi)) if hi.saturating_sub(lo) <= 1_000_000 => {
                    let sample = (lo as f64) + draw * ((hi - lo) as f64);
                    0.75 * v + 0.25 * sample
                }
                _ => {
                    let shifted = v + (draw - 0.5) * 2.0;
                    let lo_clamped = match cbox.lower.finite() {
                        Some(lo) => shifted.max(lo as f64),
                        None => shifted,
                    };
                    match cbox.upper.finite() {
                        Some(hi) => lo_clamped.min(hi as f64),
                        None => lo_clamped,
                    }
                }
            }
        })
        .collect()
}

fn hash_int_vector(vals: &[i64], mask: &[bool]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (idx, (&v, &active)) in vals.iter().zip(mask.iter()).enumerate() {
        if active {
            h ^= (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(13) ^ (u64::try_from(idx).unwrap_or(0));
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }

    h
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::model;
    use milp_model::policy;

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
        let res = super::run_feasibility_pump(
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
        let res = super::run_feasibility_pump(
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
        let res = super::run_feasibility_pump(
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
        a = super::next_alpha_ppm(a, 0, super::PUMP_ALPHA_DECAY_PER_MILLE);
        assert_eq!(a, 375);
        a = super::next_alpha_ppm(a, 1, super::PUMP_ALPHA_DECAY_PER_MILLE);
        assert_eq!(a, 281);
        for stall in 2..6 {
            a = super::next_alpha_ppm(a, stall, super::PUMP_ALPHA_DECAY_PER_MILLE);
            assert!(a > 0, "alpha must decay smoothly before stall {stall}");
        }
        assert_eq!(
            super::next_alpha_ppm(a, 6, super::PUMP_ALPHA_DECAY_PER_MILLE),
            0
        );
        assert_eq!(
            super::next_alpha_ppm(0, 0, super::PUMP_ALPHA_DECAY_PER_MILLE),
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
            let p1 = super::perturb_seed_primals(&seed, &tr, &km, &mut rng1);
            let p2 = super::perturb_seed_primals(&seed, &tr, &km, &mut rng2);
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
            let mut ctx = super::PerturbContext {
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
            super::perturb_cycling_target(&mut ctx, &mut clk);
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
        let res = super::run_feasibility_pump(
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
        let mut inc = crate::heur::row_eval::IncrementalRows::from_model_widened_continuous(
            &km, &vals, &mut frame,
        )
        .expect("inc");
        assert_eq!(inc.total_violated(), 1);
        super::quick_violated_local_repair(&km, tr.boxes(), &mut vals, &mut inc, &obj, &mut frame);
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

        let cand = super::run_feasibility_pump(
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
            super::pump_completion_cap_sub(100, big_cap, Some(wu(10_000))),
            wu(crate::heur::adapter::SIBLING_COMPLETION_MIN_WU)
        );
        assert_eq!(
            super::pump_completion_cap_sub(100, big_cap, Some(wu(100_000))),
            wu(400_000)
        );
        assert_eq!(
            super::pump_completion_cap_sub(100, big_cap, Some(wu(1_000_000))),
            wu(4_000_000)
        );
        assert_eq!(
            super::pump_completion_cap_sub(100, wu(50_000), Some(wu(100_000))),
            wu(50_000)
        );
        assert_eq!(
            super::pump_completion_cap_sub(100, big_cap, None),
            wu(8_192)
        );
        assert_eq!(
            super::pump_completion_cap_sub(2_000, big_cap, None),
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
            out,
            crate::heur::verify::RuleOutcome::Candidate(_)
        ));
        assert_eq!(live_lp.primal_iterate(), Some(orig_primal));
    }
}
