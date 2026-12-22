//! Sphere and distance-constrained incumbent neighborhoods (`DINS`,
//! `LocalBranching`, and `Proximity`).

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::policy;

use super::super::prop;
use crate as heur;
use crate::pool;
use crate::submip;
use crate::verify;

pub(crate) fn run_dins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &pool::CandidatePool,
    ctx: super::super::SubMipContext<'_>,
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
    let best_vals = best_entry.candidate.values.as_slice();
    let partner_vals = pool
        .diverse_partner(km)
        .map(|p| p.candidate.values.as_slice());

    let mut fixed = Vec::new();
    let mut hamming_binaries = Vec::new();
    let mut total_ints = 0_usize;
    let cols = km.columns();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    let common = cols.len().min(best_vals.len());
    let (head_cols, tail_cols) = cols.split_at(common);
    let head_best = best_vals.get(..common).unwrap_or(&[]);
    let mut partner_iter = partner_vals.map(<[number::Rational]>::iter);
    for (spec, best_r) in head_cols.iter().zip(head_best.iter()) {
        let partner_r = partner_iter.as_mut().and_then(Iterator::next);
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(v_best) = best_r.as_i128().and_then(|v| i64::try_from(v).ok()) else {
            continue;
        };
        let rx = relaxation.value(spec.id).unwrap_or(v_best as f64);
        let pool_agrees = partner_r
            .and_then(number::Rational::as_i128)
            .is_none_or(|v| v == i128::from(v_best));

        if (rx - (v_best as f64)).abs() <= 0.35 && pool_agrees {
            fixed.push((spec.id, v_best));
        } else if spec.binary && (v_best == 0 || v_best == 1) {
            hamming_binaries.push((spec.id, v_best));
        }
    }
    for spec in tail_cols {
        if spec.integrality == problem::column::Integrality::Integer {
            total_ints = total_ints.saturating_add(1);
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
    super::super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    let best_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, best_vals);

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
    ctx: super::super::SubMipContext<'_>,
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
    super::super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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
    ctx: super::super::SubMipContext<'_>,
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
    super::super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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
