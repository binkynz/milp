//! Incumbent-guided large-neighborhood search builders (`RINS`, `Crossover`,
//! `DINS`, `LocalBranching`, and `Proximity`).

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_model::kernel::{model, propagation, structure};
use milp_model::policy;

use super::prop;
use crate as heur;
use crate::neighborhood_util;
use crate::pool;
use crate::submip;
use crate::verify;

pub(crate) fn run_rins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    incumbent: &[number::Rational],
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || heur_policy.submip.rins_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut agreed = Vec::new();
    let mut soft_pool: Vec<(f64, problem::column::Id, i64)> = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        if matches!((spec.lower.finite(), spec.upper.finite()), (Some(l), Some(h)) if l == h) {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(inc_val) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let Some(rx) = relaxation.value(spec.id) else {
            continue;
        };
        if !rx.is_finite() {
            continue;
        }
        let diff = (rx - (inc_val as f64)).abs();
        if diff <= 1e-6 {
            agreed.push((spec.id, inc_val));
        } else {
            soft_pool.push((diff, spec.id, inc_val));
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
    for (col_id, inc_val) in agreed {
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
        if let Some(committed) = prop::try_commit_fixing(&mut prop_ctx, col_id, inc_val)? {
            if committed {
                fixed.push((col_id, inc_val));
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

    if unfixed_tracker.free_ints() > 1 && fixed.len() < target {
        neighborhood_util::record_sort_ops(soft_pool.len(), prop_ctx.clock);
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (diff, col_id, inc_val) in soft_pool {
            if diff > super::MAX_COMPATIBLE_ROUND_DIFF
                || fixed.len() >= target
                || unfixed_tracker.free_ints() <= 1
                || prop_ctx.clock.is_frame_expired()
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let prev_entries = prop_ctx.trial_trail.entries().len();
            if let Some(committed) = prop::try_commit_fixing(&mut prop_ctx, col_id, inc_val)? {
                if committed {
                    fixed.push((col_id, inc_val));
                }
                unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
            }
        }
    }

    if fixed.is_empty() || unfixed_tracker.free_ints() == 0 {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let extra_rows = Vec::new();
    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };

    submip::run_submip_with_extras(
        km,
        &spec,
        ctx.extras(&[], submip::SubMipSearchMode::Optimality),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

pub(crate) fn run_crossover_with_context(
    km: &model::Model,
    best: &[number::Rational],
    partner: &[number::Rational],
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || heur_policy.submip.crossover_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let abs_costs = neighborhood_util::compute_abs_costs(km, ctx.active_slot, clock);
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

    let mut agreed_cands: Vec<(bool, u32, u64, problem::column::Id, i64)> = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(v1) = best
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let Some(v2) = partner
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        if v1 == v2 {
            let cost = abs_costs.get(c).copied().unwrap_or(0);
            let locks = super::restricting_locks(spec, v1, st.locks.get(spec.id));
            agreed_cands.push((cost > 0, locks, cost, spec.id, v1));
        }
    }

    if !prop::meets_fixing_ratio(
        total_ints,
        agreed_cands.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(submip::SubMipOutcome::default());
    }

    super::sort_safety_cands(&mut agreed_cands, clock);
    let init_len = if total_ints > 6 {
        let max_initial_fixed = total_ints.saturating_sub((total_ints / 7).max(5)).max(1);
        agreed_cands.len().min(max_initial_fixed)
    } else {
        agreed_cands.len()
    };

    let mut fixed = Vec::with_capacity(init_len);
    let mut zero_cost_len = 0_usize;
    for &(has_cost, _, _, col_id, val) in agreed_cands.iter().take(init_len) {
        fixed.push((col_id, val));
        if !has_cost {
            zero_cost_len = fixed.len();
        }
    }
    let hard_fixed_len = fixed.len();

    let best_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, best);
    let extra_rows = Vec::new();
    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

    let mut spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_obj),
        source: heur::CandidateSource::Crossover,
        rule: Some(heur::RuleFamily::Crossover),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };

    let submip_extras = ctx.extras(&[], submip::SubMipSearchMode::Optimality);

    super::relax_and_retry_submip(
        km,
        &mut spec,
        submip_extras,
        &ctx,
        super::RelaxRetryBounds {
            hard_fixed_len,
            zero_cost_hard_len: zero_cost_len,
        },
        cancel,
        clock,
    )
}

pub(crate) fn run_dins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &pool::CandidatePool,
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.dins_enabled == policy::Switch::Off {
        return Ok(submip::SubMipOutcome::default());
    }
    let Some(best_entry) = pool.best() else {
        return Ok(submip::SubMipOutcome::default());
    };
    let partner_vals = pool
        .diverse_partner(km)
        .map(|p| p.candidate.values.as_slice());

    let mut fixed = Vec::new();
    let mut hamming_binaries = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(v_best) = best_entry
            .candidate
            .values
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let rx = relaxation.value(spec.id).unwrap_or(v_best as f64);
        let pool_agrees = partner_vals
            .and_then(|pv| pv.get(c))
            .and_then(|r| r.as_i128())
            .is_none_or(|v| v == i128::from(v_best));

        if (rx - (v_best as f64)).abs() <= 0.35 && pool_agrees {
            fixed.push((spec.id, v_best));
        } else if spec.binary && (v_best == 0 || v_best == 1) {
            hamming_binaries.push((spec.id, v_best));
        }
    }

    if !prop::meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) && hamming_binaries.is_empty()
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut extra_rows = Vec::new();
    if hamming_binaries.len() > 2 {
        let radius = (hamming_binaries.len() / 3).max(2);
        if let Some(hrow) = prop::build_binary_hamming_row(&hamming_binaries, radius) {
            extra_rows.push(hrow);
        }
    }

    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    let best_obj =
        verify::evaluate_level_objective_exact(km, ctx.active_slot, &best_entry.candidate.values);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_obj),
        source: heur::CandidateSource::Dins,
        rule: Some(heur::RuleFamily::Dins),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };

    submip::run_submip_with_extras(
        km,
        &spec,
        ctx.extras(&[], submip::SubMipSearchMode::Optimality),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LocalBranchingRadius<'a> {
    PolicyAuto(Option<&'a space::Relaxed>),
}

pub(crate) fn run_local_branching_with_context(
    km: &model::Model,
    incumbent: &[number::Rational],
    radius: LocalBranchingRadius<'_>,
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let Some(dist) = prop::collect_distance_slacks(km, ctx.local_boxes, incumbent) else {
        return Ok(submip::SubMipOutcome::default());
    };
    if dist.tracked_vars == 0 || dist.terms.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let mut extra_rows = dist.extra_rows;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(dist.tracked_vars.div_ceil(8).max(1)).unwrap_or(1),
    );
    let raw_radius = match radius {
        LocalBranchingRadius::PolicyAuto(rel) => prop::derive_local_branching_radius(
            km,
            ctx.local_boxes,
            incumbent,
            rel,
            dist.tracked_vars,
            &heur_policy.submip,
            clock,
        ),
    };
    let effective_k = raw_radius.max(2).min(dist.tracked_vars);
    let Some(ones_i64) = i64::try_from(dist.ones).ok() else {
        return Ok(submip::SubMipOutcome::default());
    };
    let Some(k_i64) = i64::try_from(effective_k).ok() else {
        return Ok(submip::SubMipOutcome::default());
    };
    let Some(rhs) = k_i64.checked_sub(ones_i64) else {
        return Ok(submip::SubMipOutcome::default());
    };
    extra_rows.push(submip::SubMipExtraRow {
        terms: dist.terms,
        range: domain::Range::AtMost(rhs),
    });

    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        tightened_bounds,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        rule: Some(heur::RuleFamily::LocalBranching),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };

    submip::run_submip_with_extras(
        km,
        &spec,
        ctx.extras(&dist.extra_cols, submip::SubMipSearchMode::Optimality),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

pub(crate) fn run_proximity_with_context(
    km: &model::Model,
    incumbent: &[number::Rational],
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let Some(mut dist) = prop::collect_distance_slacks(km, ctx.local_boxes, incumbent) else {
        return Ok(submip::SubMipOutcome::default());
    };
    if dist.terms.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let mut extra_rows = prop::build_strict_cutoff_rows(km, ctx.active_slot, &inc_obj);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            dist.tracked_vars
                .saturating_add(km.level_terms(ctx.active_slot).len())
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(1),
    );
    if extra_rows.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }
    extra_rows.append(&mut dist.extra_rows);

    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        tightened_bounds,
        extra_rows,
        override_objective: Some(dist.terms),
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        rule: Some(heur::RuleFamily::Proximity),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::StopOnFirst,
    };

    submip::run_submip_with_extras(
        km,
        &spec,
        ctx.extras(&dist.extra_cols, submip::SubMipSearchMode::Optimality),
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}
