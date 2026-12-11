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

use milp_core::{clock, problem, space};

use crate::heur::{interval_sweep, pump_lp, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct};
use crate::{heur, policy};

/// Tuning parameters controlling [`run_feasibility_pump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PumpConfig {
    /// Maximum pump projection-and-rounding rounds (overrides policy default if smaller).
    pub max_rounds: u32,
    /// Initial objective blending alpha in per-mille units (`0..=1_000`).
    pub initial_alpha_ppm: u32,
    /// Per-round EMA decay factor on alpha in per-mille units (`850 == 0.85x`).
    pub alpha_decay_per_mille: u32,
    /// Minimum number of top fractional variables perturbed when cycling.
    pub min_perturbation_flips: usize,
}

impl Default for PumpConfig {
    fn default() -> Self {
        Self {
            max_rounds: 20,
            initial_alpha_ppm: 1_000,
            alpha_decay_per_mille: 850,
            min_perturbation_flips: 8,
        }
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

/// Runs the two-stage Objective Feasibility Pump inside `clock`'s active frame.
pub fn run_feasibility_pump(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: PumpRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let relaxation = req.relaxation;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }
    if heur_policy.dive_and_pump.feasibility_pump_enabled == policy::Switch::Off {
        return Ok(None);
    }

    let slot = heur::ledger::RuleFamily::FeasibilityPump.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let mut lp_engine = match req.lowered {
        Some(lowered) => pump_lp::ProjectionLp::from_lowered(Arc::clone(lowered), *lp_policy),
        None => pump_lp::ProjectionLp::new(km, *lp_policy)?,
    };
    if let Some(basis_state) = req.warm_basis {
        lp_engine.load_basis_or_adapt(basis_state);
    }
    let pivots_cap = lp_policy.max_node_pivots.get().min(
        u32::try_from(ncols)
            .unwrap_or(u32::MAX)
            .saturating_mul(2)
            .max(128),
    );

    let initial_lp = if let Some(rel) = relaxation {
        km.columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect()
    } else if let Some(solved) = lp_engine.solve_original(pivots_cap, cancel, clock)? {
        solved
    } else {
        return Ok(None);
    };

    let obj_coeffs = verify::objective_coeffs_f64(km);
    let obj_i64 = verify::objective_coeffs_i64(km);
    let obj_norm: f64 = obj_coeffs
        .iter()
        .map(|c| c * c)
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let has_binaries = km.columns().iter().any(|s| s.binary);
    let has_general_ints = km
        .columns()
        .iter()
        .any(|s| s.integrality == problem::column::Integrality::Integer && !s.binary);

    let rounds_limit = heur_policy
        .dive_and_pump
        .feasibility_pump_rounds
        .get()
        .min(cfg.max_rounds.max(1));

    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut trial_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let init_prop_cap = nnz.saturating_mul(64).clamp(16_384, 262_144);
    let mut prop_active = {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap);
        let out = prop.propagate(&mut trial_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::Conflict { .. } => return Ok(None),
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                trial_trail = trail::Trail::from_model(km);
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                false
            }
        }
    };
    let prop_round_cap = nnz.saturating_mul(8).clamp(4_096, 65_536);

    let mut cur_lp = initial_lp;
    let mut best_cand: Option<heur::PrimalCandidate> = None;

    // Stage 0: BinaryOnly (if problem mixes binaries + general ints); Stage 1: AllIntegers.
    let stages: &[bool] = if has_binaries && has_general_ints {
        &[true, false]
    } else {
        &[false]
    };

    for &binary_only in stages {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }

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

        let stage_mark = lp_engine.mark();
        let mut visited_hashes: Vec<u64> = Vec::new();
        let mut alpha_ppm = cfg.initial_alpha_ppm.min(1_000);
        let mut best_stage_target: Option<(usize, Vec<i64>)> = None;
        let mut rng = clock::DeterministicRng::new(
            0x4650_3230_5075_6d70_u64 ^ u64::from(binary_only),
            0,
            0,
            clock.worker(),
        );

        let stage_rounds = if binary_only {
            (rounds_limit / 2).max(4)
        } else {
            rounds_limit
        };

        for round in 0..stage_rounds {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }

            let mut target = vec![0_i64; ncols];
            let mut max_frac_err = 0.0_f64;

            for (c, spec) in km.columns().iter().enumerate() {
                clock.record(clock::CounterFamily::Polish, 1);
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
                let rounded = if (frac_part - 0.5).abs() <= 1e-6 {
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

            if prop_active && max_frac_err > 1e-6 {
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
                if !round_propagated(&mut rp_ctx, &mut target, clock) {
                    prop_active = false;
                }
            }

            if max_frac_err <= 1e-6 {
                // Current LP iterate is already integral on all active columns.
                if let Some(cand) = verify::complete_and_verify_i64(
                    km,
                    &target,
                    lp_policy,
                    heur::CandidateSource::FeasibilityPump,
                    slot,
                    cancel,
                    clock,
                )? {
                    let better = best_cand
                        .as_ref()
                        .is_none_or(|prev| cand.objective < prev.objective);
                    if better {
                        best_cand = Some(cand);
                    }
                    break;
                }
                if binary_only {
                    // Stage 0 binaries are already integral, yet did not extend to a full
                    // feasible point; advance to Stage 1 without locking binary fixings.
                    break;
                }
            }

            // Try rounding + coordinate interval repair quickly on target.
            if !binary_only {
                let mut repaired = target.clone();
                let mut rframe =
                    clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
                if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                    km,
                    &repaired,
                    &mut rframe,
                ) {
                    let _ = interval_sweep::sweep_in_place(
                        km,
                        trial_trail.boxes(),
                        &mut repaired,
                        &mut inc,
                        &obj_i64,
                        1,
                        &mut rframe,
                    );
                    let viol = inc.total_violated();
                    if best_stage_target.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                        best_stage_target = Some((viol, repaired.clone()));
                    }
                }
                let expired = rframe.is_expired();
                let _ = rframe.finish();
                if expired {
                    break;
                }
                if let Some(cand) = verify::complete_and_verify_i64(
                    km,
                    &repaired,
                    lp_policy,
                    heur::CandidateSource::FeasibilityPump,
                    slot,
                    cancel,
                    clock,
                )? {
                    let better = best_cand
                        .as_ref()
                        .is_none_or(|prev| cand.objective < prev.objective);
                    if better {
                        best_cand = Some(cand);
                    }
                    if round >= 3 {
                        break;
                    }
                }
            }

            // Detect cycles cleanly via sorted hash set; only flip non-zero deviation active columns first.
            let h = hash_int_vector(&target, &active_mask);
            if visited_hashes.binary_search(&h).is_ok() {
                let mut perturb = PerturbContext {
                    km,
                    cur_lp: &cur_lp,
                    active_mask: &active_mask,
                    min_flips: cfg.min_perturbation_flips,
                    target: &mut target,
                    rng: &mut rng,
                };
                perturb_cycling_target(&mut perturb, clock);
            } else if let Err(pos) = visited_hashes.binary_search(&h) {
                visited_hashes.insert(pos, h);
            }

            alpha_ppm = (alpha_ppm.saturating_mul(cfg.alpha_decay_per_mille)) / 1_000;

            let proj_ctx = ProjectionStep {
                km,
                target: &target,
                prev_lp: &cur_lp,
                active_mask: &active_mask,
                alpha_ppm,
                obj_coeffs: &obj_coeffs,
                obj_norm,
                pivots_cap,
            };
            let Some(next_lp) = run_projection_step(&mut lp_engine, proj_ctx, cancel, clock)?
            else {
                break;
            };
            cur_lp = next_lp;
        }

        if !binary_only
            && best_cand.is_none()
            && !clock.is_frame_expired()
            && let Some((_, mut fallback)) = best_stage_target
        {
            let mut fframe = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            if let Some(mut inc) =
                row_eval::IncrementalRows::from_model_widened_continuous(km, &fallback, &mut fframe)
            {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    trial_trail.boxes(),
                    &mut fallback,
                    &mut inc,
                    &obj_i64,
                    3,
                    &mut fframe,
                );
            }
            let _ = fframe.finish();
            if let Some(cand) = verify::complete_and_verify_i64(
                km,
                &fallback,
                lp_policy,
                heur::CandidateSource::FeasibilityPump,
                slot,
                cancel,
                clock,
            )? {
                best_cand = Some(cand);
            }
        }

        lp_engine.undo(stage_mark);
    }

    Ok(best_cand)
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
    if order.is_empty() {
        return true;
    }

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
                    ctx.prop.rollback_to(step_p_mark, ctx.trial_trail);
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
        ctx.prop.rollback_to(step_p_mark, ctx.trial_trail);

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
            ctx.prop.rollback_to(alt_p_mark, ctx.trial_trail);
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

    let _ = pframe.finish();
    ctx.trial_trail.rollback_to(round_t_mark);
    ctx.prop.rollback_to(round_p_mark, ctx.trial_trail);

    prop_kept_active
}

struct ProjectionStep<'a> {
    km: &'a model::Model,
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
    cur_lp: &'a [f64],
    active_mask: &'a [bool],
    min_flips: usize,
    target: &'a mut [i64],
    rng: &'a mut clock::DeterministicRng,
}

fn perturb_cycling_target(ctx: &mut PerturbContext<'_>, clock: &mut clock::DetClock) {
    let mut ranked: Vec<(f64, usize)> = Vec::new();
    for (c, _spec) in ctx.km.columns().iter().enumerate() {
        if !ctx.active_mask.get(c).copied().unwrap_or(false) {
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
            if matches!((spec.lower.finite(), spec.upper.finite()), (Some(lo), Some(hi)) if lo >= hi)
            {
                continue;
            }
            let jitter = ((ctx.rng.next_u64() % 1_000) as f64) * 1e-4;
            ranked.push((-(1.0 + jitter), c));
        }
    }

    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let flips = ctx.min_flips.max(ranked.len() / 8).min(ranked.len());

    for &(_, c) in ranked.iter().take(flips) {
        let Some(spec) = ctx.km.columns().get(c) else {
            continue;
        };
        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(0.0);
        let cur_t = ctx.target.get(c).copied().unwrap_or(0);
        let next = if lp_v > (cur_t as f64) + 1e-6 {
            cur_t.saturating_add(1)
        } else if lp_v < (cur_t as f64) - 1e-6 {
            cur_t.saturating_sub(1)
        } else if spec.upper.finite().is_none_or(|hi| cur_t < hi) {
            cur_t.saturating_add(1)
        } else {
            cur_t.saturating_sub(1)
        };
        let clamped = verify::clamp_i64_to_box(spec.lower, spec.upper, next);
        if let Some(slot_ref) = ctx.target.get_mut(c) {
            *slot_ref = clamped;
        }
    }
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

    use crate::kernel::model;
    use crate::policy;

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
}
