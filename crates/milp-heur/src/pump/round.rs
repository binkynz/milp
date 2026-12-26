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
    clock.record_scan(ncols.saturating_mul(2).max(1));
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

/// How fixing a column to one value ended.
enum Fixing {
    Consistent,
    Conflict,
    BudgetExpired,
}

/// Fixes `id` to `value` and propagates it, keeping the change only when that is consistent.
/// `sites` names the lower and the upper bound push in an invariant failure.
fn try_fix(
    scope: &mut trail_scope::PropagationScope<'_>,
    st: &structure::Structure,
    level_id: problem::objective::LevelId,
    (id, value): (problem::column::Id, i64),
    [lower_site, upper_site]: &'static [&'static str; 2],
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Fixing, invariant::Error> {
    let (tr_ref, prop_ref) = scope.parts();
    let mut fix_scope = trail_scope::PropagationScope::new(tr_ref, prop_ref);
    let applied = verify::push_decision_checked(
        fix_scope.trail_mut(),
        trail::Literal::lower(id, value),
        lower_site,
    )? && verify::propagate_literal_checked(
        fix_scope.trail_mut(),
        trail::Literal::upper(id, value),
        trail::TrailReason::Decision,
        upper_site,
    )?;
    let mut fixing = Fixing::Conflict;
    if applied {
        let (f_tr, f_prop) = fix_scope.parts();
        fixing = match f_prop.propagate(f_tr, st, level_id, None, frame.clock_mut()) {
            propagation::PropagateOutcome::Consistent { .. } => Fixing::Consistent,
            propagation::PropagateOutcome::Conflict { .. } => Fixing::Conflict,
            propagation::PropagateOutcome::BudgetExpired { .. } => Fixing::BudgetExpired,
            propagation::PropagateOutcome::Invariant(err) => return Err(err),
        };
    }
    if matches!(fixing, Fixing::Consistent) {
        fix_scope.commit();
    } else {
        fix_scope.rollback_and_record(frame.clock_mut());
    }

    Ok(fixing)
}

/// The integer columns in `active_mask` with their slots.
fn active_integers<'a>(
    km: &'a model::Model,
    active_mask: &'a [bool],
) -> impl Iterator<Item = (usize, &'a model::ColumnSpec)> {
    km.columns().iter().enumerate().filter(|&(c, spec)| {
        spec.integrality == problem::column::Integrality::Integer
            && active_mask.get(c).copied().unwrap_or(false)
    })
}

/// Fractional active columns, the least fractional first.
fn fixing_order(ctx: &PropagatedRoundCtx<'_>, clock: &mut clock::DetClock) -> Vec<(f64, usize)> {
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (c, _) in active_integers(ctx.km, ctx.active_mask) {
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
        return order;
    }

    let log_n = usize::try_from(order.len().ilog2().max(1)).unwrap_or(1);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(order.len().saturating_mul(log_n).div_ceil(8).max(1)).unwrap_or(1),
    );
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    order
}

/// Fixes the fractional active columns of `target` one by one under propagation, moving a target
/// that conflicts to its neighbor. Returns `false` when the propagation cap ran out first.
pub(super) fn round_propagated(
    ctx: &mut PropagatedRoundCtx<'_>,
    target: &mut [i64],
    clock: &mut clock::DetClock,
) -> Result<bool, invariant::Error> {
    let order = fixing_order(ctx, clock);
    if order.is_empty() {
        return Ok(true);
    }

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
        let (Some(cbox), Some(cell)) = (round_scope.trail().box_of(spec.id), target.get_mut(c))
        else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            continue;
        }
        if lo == hi {
            *cell = lo;
            continue;
        }

        let cand_val = (*cell).clamp(lo, hi);
        let lp_v = ctx.cur_lp.get(c).copied().unwrap_or(cand_val as f64);
        let alt_val = verify::alternative_value(cand_val, lp_v, lo, hi);
        let attempts: [(i64, &'static [&'static str; 2]); 2] = [
            (
                cand_val,
                &[
                    "pump::round_propagated::lower",
                    "pump::round_propagated::upper",
                ],
            ),
            (
                alt_val,
                &[
                    "pump::round_propagated::alt_lower",
                    "pump::round_propagated::alt_upper",
                ],
            ),
        ];
        let tries = if alt_val == cand_val { 1 } else { 2 };
        for &(value, sites) in attempts.iter().take(tries) {
            let fix = (spec.id, value);
            match try_fix(
                &mut round_scope,
                ctx.st,
                ctx.level_id,
                fix,
                sites,
                &mut pframe,
            )? {
                Fixing::Consistent => {
                    *cell = value;
                    break;
                }
                Fixing::Conflict => {}
                Fixing::BudgetExpired => {
                    prop_kept_active = false;
                    break;
                }
            }
        }
        if !prop_kept_active {
            break;
        }
    }

    for (c, spec) in active_integers(ctx.km, ctx.active_mask) {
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
) -> Result<pump_lp::ProjectionSolve, heur::HeurError> {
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
