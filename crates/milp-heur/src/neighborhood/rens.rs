//! Relaxation Enforced Neighborhood Search (`RENS`) builder.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::{model, propagation, structure};
use milp_model::policy;

use super::prop;
use crate as heur;
use crate::neighborhood_util;
use crate::submip;
use crate::verify;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RensFractionalMode {
    Tighten,
    LeaveOpen,
}

pub(crate) fn run_rens_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || heur_policy.submip.rens_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let abs_costs = neighborhood_util::compute_abs_costs(km, ctx.active_slot, clock);

    let mut integral_cands: Vec<(bool, u32, u64, problem::column::Id, i64)> = Vec::new();
    let mut frac_cands: Vec<(f64, u64, problem::column::Id, i64, i64, i64)> = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for spec in km.columns() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        if matches!((spec.lower.finite(), spec.upper.finite()), (Some(l), Some(h)) if l == h) {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(rx) = relaxation.value(spec.id) else {
            continue;
        };
        if !rx.is_finite() {
            continue;
        }
        let rounded = rx.round();
        let diff = (rx - rounded).abs();
        let rounded_val = verify::round_f64_in_box(spec.lower, spec.upper, rounded);
        let cost = abs_costs.get(spec.id.slot()).copied().unwrap_or(0);
        if diff <= 1e-6 {
            integral_cands.push((cost > 0, 0, cost, spec.id, rounded_val));
        } else {
            let fl = verify::round_f64_in_box(spec.lower, spec.upper, rx.floor());
            let ce = verify::round_f64_in_box(spec.lower, spec.upper, rx.ceil()).max(fl);
            frac_cands.push((diff, cost, spec.id, rounded_val, fl, ce));
        }
    }

    if total_ints <= 1 {
        return Ok(submip::SubMipOutcome::default());
    }

    let owned_st;
    let st = match ctx.structure {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(submip::SubMipOutcome::default());
            }
            &owned_st
        }
    };

    let discovery = ctx.incumbent_state.is_absent();
    if discovery {
        for cand in &mut integral_cands {
            if let Some(spec) = km.columns().get(cand.3.slot()) {
                cand.1 = super::restricting_locks(spec, cand.4, st.locks.get(cand.3));
            }
        }
    }

    let level_id = km
        .levels()
        .get(ctx.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let prop_budget = prop::prop_budget_sub_ticks(km, heur_policy);
    let mut prop_spent = 0_u64;
    let (mut prop, mut trial_trail, mut prop_active) = if let Some((cloned_prop, cloned_trail)) =
        verify::completion_stage::setup::try_clone_root_propagation(
            ctx.root_prop,
            km,
            ctx.local_boxes,
            ctx.active_slot,
            clock,
        ) {
        (cloned_prop, cloned_trail, true)
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(
                km,
                ctx.shared_model,
                ctx.local_boxes,
            ),
        ) {
            return Ok(submip::SubMipOutcome::default());
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, ctx.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, ctx.local_boxes)?
        else {
            return Ok(submip::SubMipOutcome::default());
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, ctx.local_boxes),
        );
        let active = {
            let mut pframe = clock.push_frame_sub_ticks(prop_budget);
            let out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            prop_spent = prop_spent.saturating_add(pframe.finish());
            match out {
                propagation::PropagateOutcome::Consistent { .. } => true,
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(submip::SubMipOutcome::default());
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    if !verify::completion_stage::setup::setup_fits_frame(
                        clock,
                        verify::completion_stage::setup::propagation_setup_ops(
                            km,
                            Some(&km_arc),
                            ctx.local_boxes,
                        ),
                    ) {
                        return Ok(submip::SubMipOutcome::default());
                    }
                    let Some(fresh) = verify::completion_stage::setup::trail_from_model_and_boxes(
                        km,
                        ctx.local_boxes,
                    )?
                    else {
                        return Ok(submip::SubMipOutcome::default());
                    };
                    clock.record(
                        clock::CounterFamily::Scan,
                        verify::trail_setup_ops(km, ctx.local_boxes),
                    );
                    fresh_trail = fresh;
                    fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
                    clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
                    false
                }
            }
        };
        (fresh_prop, fresh_trail, active)
    };

    let mut fixed = Vec::new();
    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    let base_tightened_len = tightened_bounds.len();
    let mut unfixed_tracker = prop::UnfixedIntTracker::new(km, &trial_trail);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );
    let target_pm = usize::try_from(heur_policy.submip.min_fixing_ratio_per_mille.get())
        .unwrap_or(0)
        .min(999);
    let target = (total_ints.saturating_mul(target_pm))
        .div_ceil(1_000)
        .min(total_ints.saturating_sub(1));

    if discovery {
        super::sort_safety_cands(&mut integral_cands, clock);
    } else {
        neighborhood_util::record_sort_ops(integral_cands.len(), clock);
        integral_cands.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));
    }
    let mut prop_ctx = prop::TrialPropCtx {
        trial_trail: &mut trial_trail,
        prop: &mut prop,
        st,
        level_id,
        prop_active: &mut prop_active,
        prop_budget,
        prop_spent: &mut prop_spent,
        clock,
    };

    let mut scan_ops = 0_usize;
    let mut zero_cost_hard_len = 0_usize;
    for (has_cost, _, _, col_id, val) in integral_cands {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(submip::SubMipOutcome::default());
        }
        if prop_ctx.clock.is_frame_expired() || unfixed_tracker.free_ints() <= 1 {
            break;
        }
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            prop_ctx.clock.record(clock::CounterFamily::Scan, 4);
            scan_ops = 0;
        }
        let prev_entries = prop_ctx.trial_trail.entries().len();
        if let Some(committed) = prop::try_commit_fixing(&mut prop_ctx, col_id, val)? {
            if committed {
                fixed.push((col_id, val));
                if !has_cost {
                    zero_cost_hard_len = fixed.len();
                }
            }
            unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
        }
    }
    if scan_ops > 0 {
        prop_ctx.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
        );
    }
    let hard_fixed_len = fixed.len();

    if *prop_ctx.prop_active && unfixed_tracker.free_ints() > 1 && fixed.len() < target {
        frac_cands.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for &(_, _, col_id, rounded_val, _, _) in &frac_cands {
            if !*prop_ctx.prop_active
                || fixed.len() >= target
                || unfixed_tracker.free_ints() <= 1
                || prop_ctx.clock.is_frame_expired()
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let prev_entries = prop_ctx.trial_trail.entries().len();
            if let Some(committed) = prop::try_commit_fixing(&mut prop_ctx, col_id, rounded_val)? {
                if committed {
                    fixed.push((col_id, rounded_val));
                }
                unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
            }
        }
    }

    for &(_, _, col_id, _, fl, ce) in &frac_cands {
        if prop_ctx.clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(cbox) = prop_ctx.trial_trail.box_of(col_id) else {
            continue;
        };
        if cbox.fixed_value().is_some() {
            continue;
        }
        if fl == ce && unfixed_tracker.free_ints() <= 1 {
            continue;
        }
        let new_lower = cbox.lower.finite().is_none_or(|lo| fl > lo).then_some(fl);
        let new_upper = cbox.upper.finite().is_none_or(|hi| ce < hi).then_some(ce);
        if new_lower.is_none() && new_upper.is_none() {
            continue;
        }
        let prev_entries = prop_ctx.trial_trail.entries().len();
        if prop::try_commit_interval(&mut prop_ctx, col_id, new_lower, new_upper)? {
            if let Some(lo) = new_lower {
                tightened_bounds.push((col_id, domain::Side::Lower, lo));
            }
            if let Some(hi) = new_upper {
                tightened_bounds.push((col_id, domain::Side::Upper, hi));
            }
            unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
        }
    }

    if unfixed_tracker.free_ints() == 0 {
        let vals: Vec<i64> = km
            .columns()
            .iter()
            .map(|cs| {
                prop_ctx.trial_trail.box_of(cs.id).map_or(0, |b| {
                    verify::initial_integer_seed_in_box(&b, 0, st.locks.get(cs.id))
                })
            })
            .collect();
        let engine_before = clock.family_count(clock::CounterFamily::Engine);
        let fact_before = clock.family_count(clock::CounterFamily::Factorisation);
        let cand = verify::complete_and_verify_target(
            km,
            &vals,
            lp_policy,
            verify::completion_stage::CompletionTarget::new(
                heur::CandidateSource::Rens,
                Some(heur::RuleFamily::Rens),
                false,
                ctx.active_slot,
            ),
            cancel,
            clock,
        )?;
        let solved_lp = clock.family_count(clock::CounterFamily::Engine) > engine_before
            || clock.family_count(clock::CounterFamily::Factorisation) > fact_before;
        return Ok(submip::SubMipOutcome {
            candidate: cand,
            lp_solves: u64::from(solved_lp),
            presolve_infeasible: false,
            ..Default::default()
        });
    }

    if fixed.is_empty() && tightened_bounds.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds,
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rens,
        rule: Some(heur::RuleFamily::Rens),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };

    let submip_extras = ctx.extras(
        &[],
        if discovery {
            submip::SubMipSearchMode::FeasibilityFirst
        } else {
            submip::SubMipSearchMode::Optimality
        },
    );
    let mut out = submip::run_submip_with_extras(
        km,
        &spec,
        submip_extras,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )?;

    let mut frac_mode = RensFractionalMode::Tighten;
    let max_retries = if discovery { usize::MAX } else { 2_usize };
    for _ in 0..max_retries {
        if out.candidate.is_some()
            || !out.presolve_infeasible
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }
        let relaxed = match frac_mode {
            _ if spec.fixed_integers.len() > hard_fixed_len => {
                spec.fixed_integers.truncate(hard_fixed_len);
                !spec.fixed_integers.is_empty() || !spec.tightened_bounds.is_empty()
            }
            _ if discovery
                && zero_cost_hard_len > 0
                && spec.fixed_integers.len() > zero_cost_hard_len =>
            {
                spec.fixed_integers.truncate(zero_cost_hard_len);
                !spec.fixed_integers.is_empty() || !spec.tightened_bounds.is_empty()
            }
            RensFractionalMode::Tighten if spec.tightened_bounds.len() > base_tightened_len => {
                frac_mode = RensFractionalMode::LeaveOpen;
                spec.tightened_bounds.truncate(base_tightened_len);
                !spec.fixed_integers.is_empty() || !spec.tightened_bounds.is_empty()
            }
            _ if spec.fixed_integers.len() > 1 => {
                frac_mode = RensFractionalMode::LeaveOpen;
                spec.fixed_integers.truncate(spec.fixed_integers.len() / 2);
                true
            }
            _ => false,
        };
        if !relaxed {
            break;
        }
        let mut retry = submip::run_submip_with_extras(
            km,
            &spec,
            submip_extras,
            heur_policy,
            lp_policy,
            cancel,
            clock,
        )?;
        retry.lp_solves = retry.lp_solves.saturating_add(out.lp_solves);
        out = retry;
    }

    Ok(out)
}
