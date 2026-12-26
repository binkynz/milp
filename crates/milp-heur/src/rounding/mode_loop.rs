//! Per-mode column rounding, propagation trials, and direct integral LP fast path.

use milp_core::{clock, domain, invariant, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::policy;

use crate::{self as heur, verify};

pub(super) struct RoundingModeCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) relaxed: &'a [f64],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) order: &'a [(u64, usize)],
    pub(super) mode: usize,
    pub(super) prop_budget_sub_ticks: u64,
    pub(super) initial_prop_ok: bool,
}

/// Rounds the columns from order position `from` on, each inside its current box.
fn round_without_propagation(
    ctx: &RoundingModeCtx<'_>,
    from: usize,
    cur_trail: &trail::Trail,
    vals: &mut [i64],
) {
    for &(_, rem_col) in ctx.order.get(from..).unwrap_or(&[]) {
        let Some(spec) = ctx.km.columns().get(rem_col) else {
            continue;
        };
        let cbox = cur_trail.box_of(spec.id).unwrap_or(trail::ColBox {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        });
        let rx = ctx.relaxed.get(rem_col).copied().unwrap_or(0.0);
        let obj_c = ctx.obj_coeffs.get(rem_col).copied().unwrap_or(0);
        let locks = ctx.st.locks.get(spec.id);
        if let Some(target) = vals.get_mut(rem_col) {
            *target = pick_rounding_target(&cbox, rx, obj_c, locks, ctx.mode);
        }
    }
}

/// How fixing a column to one value ended.
enum TryEnd {
    Holds,
    Conflict,
    Expired,
}

/// Fixes a column with box `lo..=hi` to `try_val` and propagates within `prop_left` sub-ticks,
/// undoing a value that does not hold. Also returns the propagation work spent.
fn try_value(
    ctx: &RoundingModeCtx<'_>,
    (id, lo, hi): (problem::column::Id, i64, i64),
    try_val: i64,
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    prop_left: u64,
    clock: &mut clock::DetClock,
) -> Result<(TryEnd, u64), invariant::Error> {
    let mut scope = trail_scope::PropagationScope::new(cur_trail, prop);
    let ok_lo = try_val == lo
        || verify::push_decision_checked(
            scope.trail_mut(),
            trail::Literal {
                column: id,
                side: domain::Side::Lower,
                value: try_val,
            },
            &"rounding::push_decision::lower",
        )?;
    let ok_hi = ok_lo
        && (try_val == hi
            || verify::push_decision_checked(
                scope.trail_mut(),
                trail::Literal {
                    column: id,
                    side: domain::Side::Upper,
                    value: try_val,
                },
                &"rounding::push_decision::upper",
            )?);
    if !ok_hi {
        scope.rollback_and_record(clock);
        return Ok((TryEnd::Conflict, 0));
    }

    let mut frame = clock.push_frame_sub_ticks(prop_left.max(1));
    let (tr_ref, prop_ref) = scope.parts();
    let outcome = prop_ref.propagate(tr_ref, ctx.st, ctx.level_id, None, frame.clock_mut());
    let spent = frame.finish();
    let end = match outcome {
        propagation::PropagateOutcome::Consistent { .. } => {
            scope.commit();
            return Ok((TryEnd::Holds, spent));
        }
        propagation::PropagateOutcome::Conflict { .. } => TryEnd::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } => TryEnd::Expired,
        propagation::PropagateOutcome::Invariant(err) => {
            scope.rollback();
            return Err(err);
        }
    };
    scope.rollback_and_record(clock);

    Ok((end, spent))
}
pub(super) fn round_mode_columns(
    ctx: &RoundingModeCtx<'_>,
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    vals: &mut [i64],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, invariant::Error> {
    let mut prop_spent_sub_ticks = 0_u64;
    let mut prop_active = ctx.initial_prop_ok;
    clock.record(
        clock::CounterFamily::Polish,
        u64::try_from(ctx.order.len().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (order_idx, &(_, col)) in ctx.order.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(false);
        }
        if clock.is_frame_expired() {
            round_without_propagation(ctx, order_idx, cur_trail, vals);
            return Ok(true);
        }

        let Some(spec) = ctx.km.columns().get(col) else {
            continue;
        };
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        let rx = ctx.relaxed.get(col).copied().unwrap_or(0.0);
        let obj_c = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
        let locks = ctx.st.locks.get(spec.id);

        if lo == hi || !prop_active || prop_spent_sub_ticks >= ctx.prop_budget_sub_ticks {
            if let Some(target) = vals.get_mut(col) {
                *target = pick_rounding_target(&cbox, rx, obj_c, locks, ctx.mode);
            }
            continue;
        }

        let (primary, floor_val, ceil_val) =
            pick_rounding_target_with_bounds(&cbox, rx, obj_c, locks, ctx.mode);
        let alt = if primary == floor_val {
            ceil_val
        } else {
            floor_val
        };
        let mut assigned = false;
        for (try_idx, &try_val) in [primary, alt].iter().enumerate() {
            if try_idx == 1 && alt == primary {
                continue;
            }
            if try_val < lo || try_val > hi {
                continue;
            }
            let prop_left = ctx
                .prop_budget_sub_ticks
                .saturating_sub(prop_spent_sub_ticks);
            let (end, spent) = try_value(
                ctx,
                (spec.id, lo, hi),
                try_val,
                (cur_trail, prop),
                prop_left,
                clock,
            )?;
            prop_spent_sub_ticks = prop_spent_sub_ticks.saturating_add(spent);
            match end {
                TryEnd::Holds => {
                    if let Some(target) = vals.get_mut(col) {
                        *target = try_val;
                    }
                    assigned = true;
                    break;
                }
                TryEnd::Conflict => {}
                TryEnd::Expired => {
                    prop_active = false;
                    break;
                }
            }
        }
        if !assigned && let Some(target) = vals.get_mut(col) {
            *target = primary;
        }
    }

    Ok(true)
}

pub(super) fn rounding_prop_budget_sub_ticks(
    ncols: usize,
    nnz: usize,
    stage_budget_sub_ticks: Option<u64>,
    node_work_cap_sub_ticks: u64,
) -> u64 {
    let col_wu = u64::try_from(ncols.max(1)).unwrap_or(1).saturating_mul(16);
    let nnz_wu = u64::try_from(nnz.max(1)).unwrap_or(1);
    let target_wu = col_wu.max(nnz_wu).max(4_096);
    let target_sub = clock::DetClock::work_units_to_sub_ticks(target_wu);
    let budget_cap = stage_budget_sub_ticks
        .unwrap_or(node_work_cap_sub_ticks)
        .saturating_div(4)
        .max(1);

    target_sub.min(budget_cap).max(1)
}

pub(super) fn try_direct_integral_lp(
    km: &model::Model,
    relaxed: &[f64],
    local_boxes: Option<&[trail::ColBox]>,
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let mut vals = Vec::with_capacity(km.num_cols());
    for (col, spec) in km.columns().iter().enumerate() {
        let rx = relaxed.get(col).copied().unwrap_or(0.0);
        if spec.integrality == problem::column::Integrality::Integer {
            let rounded = rx.round();
            if (rx - rounded).abs() > 1e-7 {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            let (lo, hi) = local_boxes
                .and_then(|boxes| boxes.get(col))
                .map_or((spec.lower, spec.upper), |b| (b.lower, b.upper));
            vals.push(verify::round_f64_in_box(lo, hi, rx));
        } else {
            vals.push(0);
        }
    }

    verify::completion_stage::skeleton::complete_or_defer_i64(
        km, &vals, lp_policy, target, cancel, clock,
    )
}

pub(super) fn pick_rounding_target(
    cbox: &trail::ColBox,
    relaxed_val: f64,
    obj_coeff: i64,
    locks: structure::LockCounts,
    mode: usize,
) -> i64 {
    let frac = relaxed_val - relaxed_val.floor();
    let near = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val);
    if frac.abs() <= 1e-7 || (1.0 - frac).abs() <= 1e-7 {
        return near;
    }

    let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.floor());
    let ce = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.ceil());
    choose_rounding_polarity(frac, near, fl, ce, obj_coeff, locks, mode)
}

fn pick_rounding_target_with_bounds(
    cbox: &trail::ColBox,
    relaxed_val: f64,
    obj_coeff: i64,
    locks: structure::LockCounts,
    mode: usize,
) -> (i64, i64, i64) {
    let fl_f = relaxed_val.floor();
    let frac = relaxed_val - fl_f;
    let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, fl_f);
    let ce = if relaxed_val.is_finite() {
        verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.ceil()).max(fl)
    } else {
        fl
    };
    let near = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val);
    if frac.abs() <= 1e-7 || (1.0 - frac).abs() <= 1e-7 {
        return (near, fl, ce);
    }

    let primary = choose_rounding_polarity(frac, near, fl, ce, obj_coeff, locks, mode);
    (primary, fl, ce)
}

#[inline]
fn choose_rounding_polarity(
    frac: f64,
    near: i64,
    fl: i64,
    ce: i64,
    obj_coeff: i64,
    locks: structure::LockCounts,
    mode: usize,
) -> i64 {
    match mode {
        0 => {
            if locks.down == 0 && locks.up > 0 {
                fl
            } else if locks.up == 0 && locks.down > 0 {
                ce
            } else if (frac - 0.5).abs() <= 1e-6 {
                if locks.down < locks.up {
                    fl
                } else if locks.up < locks.down {
                    ce
                } else if obj_coeff > 0 {
                    fl
                } else {
                    ce
                }
            } else {
                near
            }
        }
        1 => {
            if locks.down < locks.up {
                fl
            } else if locks.up < locks.down {
                ce
            } else {
                near
            }
        }
        _ => {
            if obj_coeff > 0 {
                fl
            } else if obj_coeff < 0 {
                ce
            } else {
                near
            }
        }
    }
}
