//! Full-model extension and verification of selected set-cover solutions.

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use super::{cover_model, greedy};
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
    pub(super) target: verify::completion_stage::CompletionTarget,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn finalize_cover_solution(
    ctx: &FinalizeCoverContext<'_>,
    selected: &[bool],
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let km = ctx.km;
    let st = ctx.st;
    let cover = ctx.cover;
    let ncols = km.num_cols();
    let cols = km.columns();
    let mut full_vals = vec![0_i64; ncols];
    let mut has_non_cover_int = false;

    for (c, spec) in cols.iter().enumerate() {
        let cbox = ctx
            .local_boxes
            .and_then(|lb| lb.get(c))
            .copied()
            .unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
        let fixed =
            matches!((cbox.lower.finite(), cbox.upper.finite()), (Some(l), Some(h)) if l == h);
        if fixed {
            if let Some(t) = full_vals.get_mut(c) {
                *t = cbox.lower.finite().unwrap_or(0);
            }
            continue;
        }
        if let Some(Some(local)) = cover.col_to_local.get(c).copied() {
            let bit = i64::from(selected.get(local).copied().unwrap_or(false));
            if let Some(t) = full_vals.get_mut(c) {
                *t = verify::clamp_i64_to_box(cbox.lower, cbox.upper, bit);
            }
            continue;
        }
        if spec.integrality == problem::column::Integrality::Integer {
            has_non_cover_int = true;
            let seed = if ctx.has_relaxation {
                let rx = ctx.relaxed.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            } else {
                verify::initial_integer_seed_in_box(
                    &cbox,
                    ctx.obj_coeffs.get(c).copied().unwrap_or(0),
                    st.locks.get(spec.id),
                )
            };
            if let Some(t) = full_vals.get_mut(c) {
                *t = seed;
            }
        } else if let Some(t) = full_vals.get_mut(c) {
            *t = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
        }
    }

    if has_non_cover_int || !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
        let Some(base_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, ctx.local_boxes)?
        else {
            return Ok(verify::completion_stage::RuleOutcome::None);
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, ctx.local_boxes),
        );
        let mut sweep_boxes: Option<Vec<trail::ColBox>> = None;
        if has_non_cover_int {
            if !verify::completion_stage::setup::setup_fits_frame(
                clock,
                verify::completion_stage::setup::propagator_setup_ops(km, ctx.shared_model),
            ) {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            let km_arc = verify::completion_stage::setup::shared_or_cloned_model(
                km,
                ctx.shared_model,
                clock,
            );
            let mut prop = propagation::Propagation::new(km_arc);
            clock.record(clock::CounterFamily::Scan, prop.setup_ops());
            let mut t_trail = base_trail.clone();
            let mut conflict = false;
            for (local, &orig) in cover.cover_cols.iter().enumerate() {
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
                    conflict = true;
                    break;
                }
            }
            if !conflict {
                let level_id = km
                    .levels()
                    .get(ctx.target.active_slot)
                    .map_or(problem::objective::LevelId::new(0), |l| l.id);
                let prop_cap =
                    verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km);
                let mut pframe = clock.push_frame_sub_ticks(prop_cap);
                let prop_out = prop.propagate(&mut t_trail, st, level_id, None, pframe.clock_mut());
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
                        sweep_boxes = Some(t_trail.boxes().to_vec());
                    }
                    propagation::PropagateOutcome::Conflict { .. } => {
                        if verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
                            return Ok(verify::completion_stage::RuleOutcome::None);
                        }
                    }
                    propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
                }
            }
        }
        if !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
            let boxes = sweep_boxes.as_deref().unwrap_or_else(|| base_trail.boxes());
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

    verify::completion_stage::skeleton::complete_or_defer_i64(
        km,
        &full_vals,
        ctx.lp_policy,
        ctx.target,
        ctx.cancel,
        clock,
    )
}

pub(super) fn finalize_ranked_solutions(
    fctx: &FinalizeCoverContext<'_>,
    solutions: Vec<greedy::CoverSolution>,
    active_slot: usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    for sol in solutions {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        match finalize_cover_solution(fctx, &sol.selected, clock)? {
            verify::completion_stage::RuleOutcome::Candidate(cand) => {
                let better = best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    best = Some(cand);
                }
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

    if let Some(cand) = best {
        return Ok(verify::completion_stage::RuleOutcome::Candidate(cand));
    }
    if !skeletons.is_empty() {
        verify::completion_stage::skeleton::rank_skeletons_by_int_obj(
            fctx.km,
            active_slot,
            &mut skeletons,
            clock,
        );
        return Ok(verify::completion_stage::RuleOutcome::PendingSkeletons(
            skeletons,
        ));
    }

    Ok(verify::completion_stage::RuleOutcome::None)
}
