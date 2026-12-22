//! Propagated rounding, LP projection dispatch, cycle perturbation, and seed perturbation.

use milp_core::{clock, domain, invariant, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};

use crate as heur;
use crate::{pump_lp, verify};

pub(super) struct PropagatedRoundCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) trial_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) cur_lp: &'a [f64],
    pub(super) active_mask: &'a [bool],
    pub(super) prop_round_cap: u64,
}

pub(super) struct RoundTargetCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) trial_trail: &'a trail::Trail,
    pub(super) cur_lp: &'a [f64],
    pub(super) active_mask: &'a [bool],
    pub(super) stall_rounds: u32,
    pub(super) consecutive_cycles: u32,
}

pub(super) fn build_rounded_target(
    ctx: &RoundTargetCtx<'_>,
    rng: &mut clock::DeterministicRng,
    clock: &mut clock::DetClock,
) -> (Vec<i64>, f64) {
    let RoundTargetCtx {
        km,
        st,
        trial_trail,
        cur_lp,
        active_mask,
        stall_rounds,
        consecutive_cycles,
    } = *ctx;
    let ncols = km.num_cols();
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
            let err = if lp_v.is_finite() {
                (lp_v - (rounded as f64)).abs()
            } else {
                0.5
            };
            max_frac_err = max_frac_err.max(err);
        }
        if let Some(slot_ref) = target.get_mut(c) {
            *slot_ref = rounded;
        }
    }

    (target, max_frac_err)
}

pub(super) fn round_propagated(
    ctx: &mut PropagatedRoundCtx<'_>,
    target: &mut [i64],
    clock: &mut clock::DetClock,
) -> Result<bool, invariant::Error> {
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
        return Ok(true);
    }

    let log_n = usize::try_from(order.len().ilog2().max(1)).unwrap_or(1);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(order.len().saturating_mul(log_n).div_ceil(8).max(1)).unwrap_or(1),
    );
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut round_scope = trail_scope::PropagationScope::new(ctx.trial_trail, ctx.prop);
    let mut pframe = clock.push_frame_sub_ticks(ctx.prop_round_cap);
    let mut prop_kept_active = true;

    for &(_, c) in &order {
        if pframe.is_expired() {
            break;
        }
        let Some(spec) = ctx.km.columns().get(c) else {
            continue;
        };
        let Some(cbox) = round_scope.trail().box_of(spec.id) else {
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
        {
            let (tr_ref, prop_ref) = round_scope.parts();
            let mut step_scope = trail_scope::PropagationScope::new(tr_ref, prop_ref);
            let lo_ok = verify::push_decision_checked(
                step_scope.trail_mut(),
                trail::Literal::lower(spec.id, cand_val),
                &"pump::round_propagated::lower",
            )?;
            let consistent = lo_ok
                && verify::propagate_literal_checked(
                    step_scope.trail_mut(),
                    trail::Literal::upper(spec.id, cand_val),
                    trail::TrailReason::Decision,
                    &"pump::round_propagated::upper",
                )?
                && {
                    let (s_tr, s_prop) = step_scope.parts();
                    match s_prop.propagate(s_tr, ctx.st, ctx.level_id, None, pframe.clock_mut()) {
                        propagation::PropagateOutcome::Consistent { .. } => true,
                        propagation::PropagateOutcome::Conflict { .. } => false,
                        propagation::PropagateOutcome::BudgetExpired { .. } => {
                            prop_kept_active = false;
                            step_scope.rollback_and_record(pframe.clock_mut());
                            break;
                        }
                        propagation::PropagateOutcome::Invariant(err) => {
                            step_scope.rollback();
                            return Err(err);
                        }
                    }
                };
            if consistent {
                step_scope.commit();
                if let Some(cell) = target.get_mut(c) {
                    *cell = cand_val;
                }
                continue;
            }
            step_scope.rollback_and_record(pframe.clock_mut());
        }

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

        let (tr_ref, prop_ref) = round_scope.parts();
        let mut alt_scope = trail_scope::PropagationScope::new(tr_ref, prop_ref);
        let alt_lo = verify::push_decision_checked(
            alt_scope.trail_mut(),
            trail::Literal::lower(spec.id, alt_val),
            &"pump::round_propagated::alt_lower",
        )?;
        let alt_ok = alt_lo
            && verify::propagate_literal_checked(
                alt_scope.trail_mut(),
                trail::Literal::upper(spec.id, alt_val),
                trail::TrailReason::Decision,
                &"pump::round_propagated::alt_upper",
            )?
            && {
                let (a_tr, a_prop) = alt_scope.parts();
                match a_prop.propagate(a_tr, ctx.st, ctx.level_id, None, pframe.clock_mut()) {
                    propagation::PropagateOutcome::Consistent { .. } => true,
                    propagation::PropagateOutcome::Conflict { .. } => false,
                    propagation::PropagateOutcome::BudgetExpired { .. } => {
                        prop_kept_active = false;
                        false
                    }
                    propagation::PropagateOutcome::Invariant(err) => {
                        alt_scope.rollback();
                        return Err(err);
                    }
                }
            };
        if alt_ok {
            alt_scope.commit();
            if let Some(cell) = target.get_mut(c) {
                *cell = alt_val;
            }
        } else {
            alt_scope.rollback_and_record(pframe.clock_mut());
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
        if let Some(cbox) = round_scope.trail().box_of(spec.id)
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
    round_scope.rollback_and_record(clock);

    Ok(prop_kept_active)
}

pub(super) struct ProjectionStep<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) target: &'a [i64],
    pub(super) prev_lp: &'a [f64],
    pub(super) active_mask: &'a [bool],
    pub(super) alpha_ppm: u32,
    pub(super) obj_coeffs: &'a [f64],
    pub(super) obj_norm: f64,
    pub(super) pivots_cap: u32,
}

pub(super) fn run_projection_step(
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

pub(super) struct PerturbContext<'a> {
    pub(super) km: &'a model::Model,
    pub(super) trial_trail: &'a trail::Trail,
    pub(super) cur_lp: &'a [f64],
    pub(super) active_mask: &'a [bool],
    pub(super) min_flips: usize,
    pub(super) max_flips: usize,
    pub(super) full_restart: bool,
    pub(super) target: &'a mut [i64],
    pub(super) rng: &'a mut clock::DeterministicRng,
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

pub(super) fn perturb_cycling_target(ctx: &mut PerturbContext<'_>, clock: &mut clock::DetClock) {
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

pub(super) fn next_alpha_ppm(alpha_ppm: u32, stall_rounds: u32, decay_per_mille: u32) -> u32 {
    if alpha_ppm == 0 || stall_rounds >= 6 {
        return 0;
    }
    let next = alpha_ppm.saturating_mul(decay_per_mille) / 1_000;
    if next < 10 { 0 } else { next }
}

pub(super) fn perturb_seed_primals(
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

pub(super) fn hash_int_vector(vals: &[i64], mask: &[bool]) -> u64 {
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
