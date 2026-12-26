//! Full-model extension and verification of selected set-cover solutions.

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use super::{cover_model, greedy};
use crate::verify::completion_stage::{CompletionTarget, Findings, RuleOutcome, setup, skeleton};
use crate::{self as heur, interval_sweep, row_eval, verify};

pub(super) struct FinalizeCoverContext<'a> {
    pub(super) km: &'a model::Model,
    pub(super) shared_model: Option<&'a Arc<model::Model>>,
    pub(super) st: &'a structure::Structure,
    pub(super) cover: &'a cover_model::CoverModel,
    pub(super) obj_coeffs: &'a [i64],
    pub(super) relaxed: &'a [f64],
    pub(super) has_relaxation: bool,
    pub(super) local_boxes: Option<&'a [trail::ColBox]>,
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) target: CompletionTarget,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

/// Extends the cover to every column: selected bits, fixed boxes, and seeds for the rest. Also
/// returns whether a free integer column lies outside the cover.
fn seed_full_point(ctx: &FinalizeCoverContext<'_>, selected: &[bool]) -> (Vec<i64>, bool) {
    let mut full_vals = vec![0_i64; ctx.km.num_cols()];
    let mut has_non_cover_int = false;
    for (c, (spec, target)) in ctx.km.columns().iter().zip(&mut full_vals).enumerate() {
        let cbox = ctx
            .local_boxes
            .and_then(|lb| lb.get(c))
            .copied()
            .unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
        *target = if let Some(fixed) = cbox.fixed_value() {
            fixed
        } else if let Some(Some(local)) = ctx.cover.col_to_local.get(c).copied() {
            let bit = i64::from(selected.get(local).copied().unwrap_or(false));
            verify::clamp_i64_to_box(cbox.lower, cbox.upper, bit)
        } else if spec.integrality != problem::column::Integrality::Integer {
            verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
        } else {
            has_non_cover_int = true;
            if ctx.has_relaxation {
                let rx = ctx.relaxed.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            } else {
                verify::initial_integer_seed_in_box(
                    &cbox,
                    ctx.obj_coeffs.get(c).copied().unwrap_or(0),
                    ctx.st.locks.get(spec.id),
                )
            }
        };
    }

    (full_vals, has_non_cover_int)
}

/// Boxes a cover leaves for its final sweep.
enum CoverBoxes {
    /// The cover is not worth finishing: its propagation does not fit the frame, or refutes a point
    /// whose integer rows all hold.
    Rejected,
    /// The cover was not propagated, or conflicts: the starting boxes apply.
    Unpropagated,
    Propagated(Vec<trail::ColBox>),
}

/// Propagates the cover from `base_trail` to the other integer columns and moves `full_vals` into
/// the resulting boxes.
fn propagate_cover(
    ctx: &FinalizeCoverContext<'_>,
    selected: &[bool],
    base_trail: &trail::Trail,
    full_vals: &mut [i64],
    clock: &mut clock::DetClock,
) -> Result<CoverBoxes, heur::HeurError> {
    let (km, cols) = (ctx.km, ctx.km.columns());
    if !setup::setup_fits_frame(clock, setup::propagator_setup_ops(km, ctx.shared_model)) {
        return Ok(CoverBoxes::Rejected);
    }
    let km_arc = setup::shared_or_cloned_model(km, ctx.shared_model, clock);
    let mut prop = propagation::Propagation::new(km_arc);
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let mut t_trail = base_trail.clone();
    for (local, &orig) in ctx.cover.cover_cols.iter().enumerate() {
        let Some(spec) = cols.get(orig) else {
            continue;
        };
        let bit = i64::from(selected.get(local).copied().unwrap_or(false));
        if !verify::push_decision_checked(
            &mut t_trail,
            trail::Literal::lower(spec.id, bit),
            &"set_cover::push_decision::lower",
        )? || !verify::propagate_literal_checked(
            &mut t_trail,
            trail::Literal::upper(spec.id, bit),
            trail::TrailReason::Decision,
            &"set_cover::propagate::upper",
        )? {
            return Ok(CoverBoxes::Unpropagated);
        }
    }

    let level_id = setup::objective_level_id(km, ctx.target.active_slot);
    let prop_cap = setup::initial_propagation_cap_sub_ticks(clock, km);
    let mut pframe = clock.push_frame_sub_ticks(prop_cap);
    let prop_out = prop.propagate(&mut t_trail, ctx.st, level_id, None, pframe.clock_mut());
    let _ = pframe.finish();
    match prop_out {
        propagation::PropagateOutcome::Consistent { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {
            for (c, spec) in cols.iter().enumerate() {
                if spec.integrality == problem::column::Integrality::Integer
                    && let Some(bx) = t_trail.box_of(spec.id)
                    && let Some(t) = full_vals.get_mut(c)
                {
                    *t = verify::clamp_i64_to_box(bx.lower, bx.upper, *t);
                }
            }
            Ok(CoverBoxes::Propagated(t_trail.boxes().to_vec()))
        }
        propagation::PropagateOutcome::Conflict { .. } => {
            if verify::pure_integer_rows_satisfied(km, full_vals, clock) {
                Ok(CoverBoxes::Rejected)
            } else {
                Ok(CoverBoxes::Unpropagated)
            }
        }
        propagation::PropagateOutcome::Invariant(err) => Err(err.into()),
    }
}

pub(super) fn finalize_cover_solution(
    ctx: &FinalizeCoverContext<'_>,
    selected: &[bool],
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    let km = ctx.km;
    let (mut full_vals, has_non_cover_int) = seed_full_point(ctx, selected);
    if has_non_cover_int || !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
        let Some(base_trail) = setup::trail_from_model_and_boxes(km, ctx.local_boxes)? else {
            return Ok(RuleOutcome::None);
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, ctx.local_boxes),
        );
        let cover_boxes = if has_non_cover_int {
            propagate_cover(ctx, selected, &base_trail, &mut full_vals, clock)?
        } else {
            CoverBoxes::Unpropagated
        };
        let boxes = match &cover_boxes {
            CoverBoxes::Rejected => return Ok(RuleOutcome::None),
            CoverBoxes::Unpropagated => base_trail.boxes(),
            CoverBoxes::Propagated(boxes) => boxes,
        };
        if !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
            let nnz_wu = u64::try_from(km.total_nnz().max(1))
                .unwrap_or(u64::MAX)
                .saturating_mul(4)
                .max(4_096);
            let sweep_cap = clock::DetClock::work_units_to_sub_ticks(nnz_wu);
            let mut sframe = clock.push_frame_sub_ticks(sweep_cap);
            if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                km,
                &full_vals,
                &mut sframe,
            ) {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    boxes,
                    &mut full_vals,
                    &mut inc,
                    ctx.obj_coeffs,
                    1,
                    &mut sframe,
                );
            }
            let _ = sframe.finish();
        }
    }

    skeleton::complete_or_defer_i64(km, &full_vals, ctx.lp_policy, ctx.target, ctx.cancel, clock)
}

pub(super) fn finalize_ranked_solutions(
    fctx: &FinalizeCoverContext<'_>,
    solutions: Vec<greedy::CoverSolution>,
    active_slot: usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    let mut found = Findings::default();
    for sol in solutions {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let outcome = finalize_cover_solution(fctx, &sol.selected, clock)?;
        found.record(outcome, clock);
    }
    if found.best.is_none() {
        skeleton::rank_skeletons_by_int_obj(fctx.km, active_slot, &mut found.skeletons, clock);
    }

    Ok(found.into_outcome())
}
