//! Large-neighborhood search builders (`RENS`, `RINS`, `Crossover`, `DINS`,
//! `LocalBranching`, and `Proximity`) backed by [`submip::run_submip`].
//!
//! Eliminates arbitrary cutoff-term drops (`MAX_RINS_CUTOFF_TERMS`), fixes
//! semi-bounded general integers safely, enforces `min_fixing_ratio_per_mille`
//! uniformly across fixing neighborhoods, and supports both feasibility-guided
//! Hamming spheres and objective-cutoff proximity search.
//!
//! Follows Danna, Rothberg, and Le Pape (2005) (*RINS*), Berthold (2006)
//! (*RENS*), Rothberg (2007) (*Crossover*), Ghosh (2007) (*DINS*), Fischetti and
//! Lodi (2003) (*Local Branching*), and Fischetti and Monaci (2014) (*Proximity
//! Search*).

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;

use crate::heur::{ledger, submip, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

const MAX_SOFT_FIXING_RATIO_PER_MILLE: usize = 250;
const MAX_COMPATIBLE_ROUND_DIFF: f64 = 0.25;

pub(crate) struct SubMipContext<'a> {
    pub(crate) structure: Option<&'a structure::Structure>,
    pub(crate) warm_basis: Option<submip::WarmBasisHint<'a>>,
    pub(crate) heur_policy: &'a policy::HeurPolicy,
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
}

/// Runs Relaxation-Enforced Neighborhood Search (`RENS`) prior to an incumbent,
/// incrementally propagating integral LP fixings, compatible near-integral fixings
/// up to `<= 250‰`, and `[floor(x), ceil(x)]` box tightenings without creating
/// infeasible sub-MIPs.
pub fn run_rens(
    km: &model::Model,
    relaxation: &space::Relaxed,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_rens_with_context(km, relaxation, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_rens_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    ctx: SubMipContext<'_>,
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

    let mut abs_costs = vec![0_u64; km.num_cols()];
    if !km.levels().is_empty() {
        for term in km.level_terms(0) {
            if let Some(cell) = abs_costs.get_mut(term.column.slot()) {
                *cell = (*cell).max(term.coeff.unsigned_abs());
            }
        }
    }

    let mut integral_cands: Vec<(u64, problem::column::Id, i64)> = Vec::new();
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
            integral_cands.push((cost, spec.id, rounded_val));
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

    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut trial_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let prop_budget = nnz
        .saturating_mul(256)
        .clamp(16_384, 262_144)
        .min((heur_policy.submip.submip_work_cap.sub_ticks() / 4).max(16_384));
    let mut prop_spent = 0_u64;
    let mut prop_active = {
        let mut pframe = clock.push_frame_sub_ticks(prop_budget);
        let out = prop.propagate(&mut trial_trail, st, level_id, None, pframe.clock_mut());
        prop_spent = prop_spent.saturating_add(pframe.finish());
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(submip::SubMipOutcome::default());
            }
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                trial_trail = trail::Trail::from_model(km);
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                false
            }
        }
    };

    let mut fixed = Vec::new();
    let mut tightened_bounds = Vec::new();
    let mut unfixed_tracker = UnfixedIntTracker::new(km, &trial_trail);
    let target_pm = usize::try_from(heur_policy.submip.min_fixing_ratio_per_mille.get())
        .unwrap_or(0)
        .min(MAX_SOFT_FIXING_RATIO_PER_MILLE);
    let target = (total_ints.saturating_mul(target_pm))
        .div_ceil(1_000)
        .min(total_ints.saturating_sub(1));

    integral_cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut prop_ctx = TrialPropCtx {
        trial_trail: &mut trial_trail,
        prop: &mut prop,
        st,
        level_id,
        prop_active: &mut prop_active,
        prop_budget,
        prop_spent: &mut prop_spent,
        clock,
    };

    for (_, col_id, val) in integral_cands {
        if prop_ctx.clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            return Ok(submip::SubMipOutcome::default());
        }
        if unfixed_tracker.free_ints() <= 1 {
            break;
        }
        let prev_entries = prop_ctx.trial_trail.entries().len();
        if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, val) {
            if committed {
                fixed.push((col_id, val));
            }
            unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
        }
    }
    let hard_fixed_len = fixed.len();

    if unfixed_tracker.free_ints() > 1 && fixed.len() < target && *prop_ctx.prop_active {
        frac_cands.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for &(diff, _, col_id, rounded_val, _, _) in &frac_cands {
            if diff > MAX_COMPATIBLE_ROUND_DIFF
                || fixed.len() >= target
                || unfixed_tracker.free_ints() <= 1
                || !*prop_ctx.prop_active
                || prop_ctx.clock.is_frame_expired()
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let prev_entries = prop_ctx.trial_trail.entries().len();
            if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, rounded_val) {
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
        let tighten_lo = cbox.lower.finite().is_none_or(|lo| fl > lo);
        let tighten_hi = cbox.upper.finite().is_none_or(|hi| ce < hi);
        if !tighten_lo && !tighten_hi {
            continue;
        }
        let prev_entries = prop_ctx.trial_trail.entries().len();
        if try_commit_interval(&mut prop_ctx, col_id, fl, ce, tighten_lo, tighten_hi) {
            if tighten_lo {
                tightened_bounds.push((col_id, domain::Side::Lower, fl));
            }
            if tighten_hi {
                tightened_bounds.push((col_id, domain::Side::Upper, ce));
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
        let cand = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rens,
            ledger::RuleFamily::Rens.slot(),
            cancel,
            clock,
        )?;
        return Ok(submip::SubMipOutcome {
            candidate: cand,
            lp_solves: 0,
            presolve_infeasible: false,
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
        slot: ledger::RuleFamily::Rens.slot(),
    };

    let out = submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )?;

    if out.candidate.is_none()
        && out.presolve_infeasible
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
    {
        let relaxed = if spec.fixed_integers.len() > hard_fixed_len {
            spec.fixed_integers.truncate(hard_fixed_len);
            !spec.fixed_integers.is_empty() || !spec.tightened_bounds.is_empty()
        } else if spec.fixed_integers.len() > 1 {
            spec.fixed_integers.truncate(spec.fixed_integers.len() / 2);
            true
        } else {
            false
        };
        if relaxed {
            return submip::run_submip_detailed(
                km,
                &spec,
                ctx.warm_basis,
                heur_policy,
                lp_policy,
                cancel,
                clock,
            );
        }
    }

    Ok(out)
}

/// Runs Relaxation-Induced Neighborhood Search (`RINS`), incrementally propagating
/// integer agreements and compatible near-agreements up to `<= 250‰` while imposing
/// an exact strict-improvement cutoff constraint across all objective terms.
pub fn run_rins(
    km: &model::Model,
    relaxation: &space::Relaxed,
    incumbent: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_rins_with_context(km, relaxation, incumbent, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_rins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    incumbent: &[number::Rational],
    ctx: SubMipContext<'_>,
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

    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut trial_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let prop_budget = nnz
        .saturating_mul(256)
        .clamp(16_384, 262_144)
        .min((heur_policy.submip.submip_work_cap.sub_ticks() / 4).max(16_384));
    let mut prop_spent = 0_u64;
    let mut prop_active = {
        let mut pframe = clock.push_frame_sub_ticks(prop_budget);
        let out = prop.propagate(&mut trial_trail, st, level_id, None, pframe.clock_mut());
        prop_spent = prop_spent.saturating_add(pframe.finish());
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(submip::SubMipOutcome::default());
            }
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                trial_trail = trail::Trail::from_model(km);
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                false
            }
        }
    };

    let mut fixed = Vec::new();
    let mut unfixed_tracker = UnfixedIntTracker::new(km, &trial_trail);
    let target_pm = usize::try_from(heur_policy.submip.min_fixing_ratio_per_mille.get())
        .unwrap_or(0)
        .min(MAX_SOFT_FIXING_RATIO_PER_MILLE);
    let target = (total_ints.saturating_mul(target_pm))
        .div_ceil(1_000)
        .min(total_ints.saturating_sub(1));

    let mut prop_ctx = TrialPropCtx {
        trial_trail: &mut trial_trail,
        prop: &mut prop,
        st,
        level_id,
        prop_active: &mut prop_active,
        prop_budget,
        prop_spent: &mut prop_spent,
        clock,
    };

    for (col_id, inc_val) in agreed {
        if prop_ctx.clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            return Ok(submip::SubMipOutcome::default());
        }
        if unfixed_tracker.free_ints() <= 1 {
            break;
        }
        let prev_entries = prop_ctx.trial_trail.entries().len();
        if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, inc_val) {
            if committed {
                fixed.push((col_id, inc_val));
            }
            unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
        }
    }

    if unfixed_tracker.free_ints() > 1 && fixed.len() < target && *prop_ctx.prop_active {
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (diff, col_id, inc_val) in soft_pool {
            if diff > MAX_COMPATIBLE_ROUND_DIFF
                || fixed.len() >= target
                || unfixed_tracker.free_ints() <= 1
                || !*prop_ctx.prop_active
                || prop_ctx.clock.is_frame_expired()
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let prev_entries = prop_ctx.trial_trail.entries().len();
            if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, inc_val) {
                if committed {
                    fixed.push((col_id, inc_val));
                }
                unfixed_tracker.advance(km, prop_ctx.trial_trail, prev_entries);
            }
        }
    }

    if fixed.is_empty() || unfixed_tracker.free_ints() <= 1 {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let extra_rows = build_strict_cutoff_rows(km, &inc_obj);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds: Vec::new(),
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::Rins,
        slot: ledger::RuleFamily::Rins.slot(),
    };

    submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

/// Runs multi-incumbent `Crossover`, fixing integer coordinates shared across
/// `best` and `partner` incumbents and exploring the free disagreement core.
pub fn run_crossover(
    km: &model::Model,
    best: &[number::Rational],
    partner: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_crossover_with_context(km, best, partner, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_crossover_with_context(
    km: &model::Model,
    best: &[number::Rational],
    partner: &[number::Rational],
    ctx: SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.crossover_enabled == policy::Switch::Off {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut fixed = Vec::new();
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
            fixed.push((spec.id, v1));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(submip::SubMipOutcome::default());
    }

    let best_obj = verify::evaluate_level_objective_exact(km, 0, best);
    let extra_rows = build_strict_cutoff_rows(km, &best_obj);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds: Vec::new(),
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_obj),
        source: heur::CandidateSource::Crossover,
        slot: ledger::RuleFamily::Crossover.slot(),
    };

    submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

/// Runs Distance-Induced Neighborhood Search (`DINS`), combining soft consensus
/// fixing across LP and pool incumbents with bounded Hamming distance slacking
/// safely over binaries while leaving semi-bounded integers uncorrupted.
pub fn run_dins(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &ledger::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_dins_with_context(km, relaxation, pool, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_dins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &ledger::CandidatePool,
    ctx: SubMipContext<'_>,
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

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) && hamming_binaries.len() < 4
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut extra_rows = build_strict_cutoff_rows(km, &best_entry.candidate.objective);
    if !hamming_binaries.is_empty() {
        let radius = (hamming_binaries.len() / 3).clamp(2, 16);
        if let Some(hrow) = build_binary_hamming_row(&hamming_binaries, radius) {
            extra_rows.push(hrow);
        }
    }

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds: Vec::new(),
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_entry.candidate.objective.clone()),
        source: heur::CandidateSource::Dins,
        slot: ledger::RuleFamily::Dins.slot(),
    };

    submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

/// Runs asymmetric `LocalBranching` around `incumbent` within Hamming radius `k`.
pub fn run_local_branching(
    km: &model::Model,
    incumbent: &[number::Rational],
    radius: usize,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_local_branching_with_context(km, incumbent, radius, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_local_branching_with_context(
    km: &model::Model,
    incumbent: &[number::Rational],
    radius: usize,
    ctx: SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut bin_targets = Vec::new();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (c, spec) in km.columns().iter().enumerate() {
        if !spec.binary {
            continue;
        }
        if let Some(v) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|iv| i64::try_from(iv).ok())
            && (v == 0 || v == 1)
        {
            bin_targets.push((spec.id, v));
        }
    }

    if bin_targets.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let mut extra_rows = build_strict_cutoff_rows(km, &inc_obj);
    let effective_k = radius.max(2).min(bin_targets.len());
    if let Some(hrow) = build_binary_hamming_row(&bin_targets, effective_k) {
        extra_rows.push(hrow);
    }

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        tightened_bounds: Vec::new(),
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        slot: ledger::RuleFamily::LocalBranching.slot(),
    };

    submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

/// Runs Fischetti-Monaci `Proximity` search minimizing Hamming distance to `incumbent`
/// subject to a strict objective-improvement cutoff constraint.
pub fn run_proximity(
    km: &model::Model,
    incumbent: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        structure: None,
        warm_basis: None,
        heur_policy,
        lp_policy,
    };
    let out = run_proximity_with_context(km, incumbent, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_proximity_with_context(
    km: &model::Model,
    incumbent: &[number::Rational],
    ctx: SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let heur_policy = ctx.heur_policy;
    let lp_policy = ctx.lp_policy;
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut dist_terms = Vec::new();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (c, spec) in km.columns().iter().enumerate() {
        if !spec.binary {
            continue;
        }
        if let Some(v) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|iv| i64::try_from(iv).ok())
        {
            if v == 0 {
                dist_terms.push((spec.id, 1_i64));
            } else if v == 1 {
                dist_terms.push((spec.id, -1_i64));
            }
        }
    }

    if dist_terms.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let extra_rows = build_strict_cutoff_rows(km, &inc_obj);
    if extra_rows.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        tightened_bounds: Vec::new(),
        extra_rows,
        override_objective: Some(dist_terms),
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        slot: ledger::RuleFamily::Proximity.slot(),
    };

    submip::run_submip_detailed(
        km,
        &spec,
        ctx.warm_basis,
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

struct TrialPropCtx<'a> {
    trial_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    prop_active: &'a mut bool,
    prop_budget: u64,
    prop_spent: &'a mut u64,
    clock: &'a mut clock::DetClock,
}

struct UnfixedIntTracker {
    fixed_flags: Vec<bool>,
    free_ints: usize,
}

impl UnfixedIntTracker {
    fn new(km: &model::Model, trail_state: &trail::Trail) -> Self {
        let mut fixed_flags = vec![true; km.num_cols()];
        let mut free_ints = 0_usize;
        for (slot, spec) in km.columns().iter().enumerate() {
            if spec.integrality == problem::column::Integrality::Integer
                && trail_state
                    .box_of(spec.id)
                    .is_some_and(|b| b.fixed_value().is_none())
            {
                if let Some(flag) = fixed_flags.get_mut(slot) {
                    *flag = false;
                }
                free_ints = free_ints.saturating_add(1);
            }
        }

        Self {
            fixed_flags,
            free_ints,
        }
    }

    const fn free_ints(&self) -> usize {
        self.free_ints
    }

    fn advance(&mut self, km: &model::Model, trail_state: &trail::Trail, prev_entries: usize) {
        let entries = trail_state.entries();
        let start = prev_entries.min(entries.len());
        for entry in entries.get(start..).unwrap_or(&[]) {
            let slot = entry.column.slot();
            if self.fixed_flags.get(slot).copied().unwrap_or(true) {
                continue;
            }
            if km
                .columns()
                .get(slot)
                .is_some_and(|s| s.integrality == problem::column::Integrality::Integer)
                && trail_state
                    .box_of(entry.column)
                    .is_some_and(|b| b.fixed_value().is_some())
                && let Some(flag) = self.fixed_flags.get_mut(slot)
            {
                *flag = true;
                self.free_ints = self.free_ints.saturating_sub(1);
            }
        }
    }
}

fn try_commit_fixing(
    ctx: &mut TrialPropCtx<'_>,
    col_id: problem::column::Id,
    val: i64,
) -> Option<bool> {
    let cbox = ctx.trial_trail.box_of(col_id)?;
    if !verify::in_endpoint_box_i64(cbox.lower, cbox.upper, val) {
        return None;
    }
    if cbox.fixed_value() == Some(val) {
        return Some(false);
    }

    let trail_mark = ctx.trial_trail.mark();
    let prop_mark = ctx.prop.mark();
    if ctx
        .trial_trail
        .push_decision(trail::Literal::lower(col_id, val))
        == Ok(trail::TightenOutcome::Conflict)
        || ctx.trial_trail.propagate(
            trail::Literal::upper(col_id, val),
            trail::TrailReason::Decision,
        ) == Ok(trail::TightenOutcome::Conflict)
    {
        ctx.trial_trail.rollback_to(trail_mark);
        ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
        return None;
    }

    if !*ctx.prop_active {
        return Some(true);
    }

    let rem = ctx.prop_budget.saturating_sub(*ctx.prop_spent);
    if rem == 0 {
        *ctx.prop_active = false;
        return Some(true);
    }

    let mut pframe = ctx.clock.push_frame_sub_ticks(rem);
    let out = ctx.prop.propagate(
        ctx.trial_trail,
        ctx.st,
        ctx.level_id,
        None,
        pframe.clock_mut(),
    );
    *ctx.prop_spent = ctx.prop_spent.saturating_add(pframe.finish());

    match out {
        propagation::PropagateOutcome::Consistent { .. } => Some(true),
        propagation::PropagateOutcome::Conflict { .. } => {
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
            None
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
            if ctx
                .trial_trail
                .push_decision(trail::Literal::lower(col_id, val))
                == Ok(trail::TightenOutcome::Conflict)
                || ctx.trial_trail.propagate(
                    trail::Literal::upper(col_id, val),
                    trail::TrailReason::Decision,
                ) == Ok(trail::TightenOutcome::Conflict)
            {
                ctx.trial_trail.rollback_to(trail_mark);
                return None;
            }
            Some(true)
        }
    }
}

fn try_commit_interval(
    ctx: &mut TrialPropCtx<'_>,
    col_id: problem::column::Id,
    fl: i64,
    ce: i64,
    tighten_lo: bool,
    tighten_hi: bool,
) -> bool {
    let trail_mark = ctx.trial_trail.mark();
    let prop_mark = ctx.prop.mark();

    if tighten_lo
        && ctx
            .trial_trail
            .push_decision(trail::Literal::lower(col_id, fl))
            == Ok(trail::TightenOutcome::Conflict)
    {
        ctx.trial_trail.rollback_to(trail_mark);
        ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
        return false;
    }
    if tighten_hi
        && ctx.trial_trail.propagate(
            trail::Literal::upper(col_id, ce),
            trail::TrailReason::Decision,
        ) == Ok(trail::TightenOutcome::Conflict)
    {
        ctx.trial_trail.rollback_to(trail_mark);
        ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
        return false;
    }

    if !*ctx.prop_active {
        return true;
    }

    let rem = ctx.prop_budget.saturating_sub(*ctx.prop_spent);
    if rem == 0 {
        *ctx.prop_active = false;
        return true;
    }

    let mut pframe = ctx.clock.push_frame_sub_ticks(rem);
    let out = ctx.prop.propagate(
        ctx.trial_trail,
        ctx.st,
        ctx.level_id,
        None,
        pframe.clock_mut(),
    );
    *ctx.prop_spent = ctx.prop_spent.saturating_add(pframe.finish());

    match out {
        propagation::PropagateOutcome::Consistent { .. } => true,
        propagation::PropagateOutcome::Conflict { .. } => {
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
            false
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark, ctx.trial_trail);
            false
        }
    }
}

fn meets_fixing_ratio(
    total_ints: usize,
    fixed_count: usize,
    min_ratio_per_mille: policy::PerMille,
) -> bool {
    if total_ints == 0 {
        return false;
    }
    let ratio_ppm = u128::from(u64::try_from(fixed_count).unwrap_or(0)).saturating_mul(1_000)
        / u128::from(u64::try_from(total_ints).unwrap_or(1));

    ratio_ppm >= u128::from(min_ratio_per_mille.get()) && fixed_count < total_ints
}

fn build_binary_hamming_row(
    targets: &[(problem::column::Id, i64)],
    radius: usize,
) -> Option<submip::SubMipExtraRow> {
    let mut terms = Vec::with_capacity(targets.len());
    let mut ones_count: i64 = 0;

    for &(col, val) in targets {
        if val == 0 {
            terms.push((col, 1_i64));
        } else if val == 1 {
            terms.push((col, -1_i64));
            ones_count = ones_count.saturating_add(1);
        }
    }
    if terms.is_empty() {
        return None;
    }

    let k = i64::try_from(radius).ok()?;
    let rhs = k.saturating_sub(ones_count);

    Some(submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(rhs),
    })
}

fn build_strict_cutoff_rows(
    km: &model::Model,
    incumbent_obj: &number::Rational,
) -> Vec<submip::SubMipExtraRow> {
    let Some(level0) = km.levels().first() else {
        return Vec::new();
    };
    let terms_slice = km.level_terms(0);
    if terms_slice.is_empty() {
        return Vec::new();
    }

    let shifted_obj = incumbent_obj.clone() - number::Rational::from(level0.offset);
    let Some(obj_f64) = verify::rational_to_f64(&shifted_obj) else {
        return Vec::new();
    };
    if !obj_f64.is_finite() {
        return Vec::new();
    }

    let eps = if level0.grid.is_some() { 1.0 } else { 1e-4 };
    let cutoff_i64 = if let Some(int_v) = shifted_obj.as_i128() {
        let step = 1_i128;
        let Ok(c) = i64::try_from(int_v.saturating_sub(step)) else {
            return Vec::new();
        };
        c
    } else {
        let f = (obj_f64 - eps).floor();
        if f >= (i64::MAX as f64) || f <= (i64::MIN as f64) {
            return Vec::new();
        }
        verify::round_f64_in_box(
            domain::Endpoint::Finite(i64::MIN / 4),
            domain::Endpoint::Finite(i64::MAX / 4),
            f,
        )
    };

    let terms = terms_slice.iter().map(|t| (t.column, t.coeff)).collect();

    vec![submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(cutoff_i64),
    }]
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_exact::number;

    use crate::heur::ledger;
    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn rins_crossover_dins_local_branching_and_proximity_run_cleanly() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(300);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let inc_high = vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
        ];
        let inc_alt = vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
        ];
        let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

        let rins = super::run_rins(&km, &rel, &inc_high, &heur_pol, &lp_pol, None, &mut clk)
            .expect("rins ok");
        assert!(rins.is_some());

        let cross =
            super::run_crossover(&km, &inc_high, &inc_alt, &heur_pol, &lp_pol, None, &mut clk)
                .expect("cross ok");
        assert!(cross.is_some());

        let mut pool = ledger::CandidatePool::new(4);
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_high.clone(),
                objective: number::Rational::from(11_i64),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::const_clamped(1),
            },
        );
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_alt,
                objective: number::Rational::from(7_i64),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::const_clamped(1),
            },
        );
        let dins =
            super::run_dins(&km, &rel, &pool, &heur_pol, &lp_pol, None, &mut clk).expect("dins ok");
        assert!(dins.is_some());

        let lb = super::run_local_branching(&km, &inc_high, 4, &heur_pol, &lp_pol, None, &mut clk)
            .expect("lb ok");
        assert!(lb.is_some());

        let prox = super::run_proximity(&km, &inc_high, &heur_pol, &lp_pol, None, &mut clk)
            .expect("prox ok");
        assert!(prox.is_some());
    }

    #[test]
    fn rens_and_rins_incrementally_propagate_fractional_conflicts_without_infeasible_submip() {
        // Construct a packing/covering instance across two sizes (n=6 and n=12) where
        // blind 50% rounding of x_i = 0.5 would fix all variables to 1 and violate x0+x1 <= 1.
        for n in [6_usize, 12_usize] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
            for pair in vars.chunks_exact(2) {
                if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                    b.add_linear(
                        [(x0, 1_i64), (x1, 1_i64)],
                        problem::scalar::LinearRange::eq(1_i64),
                        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    )
                    .expect("pair eq");
                }
            }
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
                .collect();
            b.add_level(
                problem::objective::Sense::Minimize,
                obj,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");

            let heur_pol = policy::HeurPolicy::default();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            // All LP values fractional at 0.5 -> diff = 0.5 > 0.25, or slightly biased 0.8 (diff=0.2 <= 0.25)
            // where every pair (0.8, 0.8) conflicts under x0 + x1 == 1 if both fixed to 1!
            let rel_vals = vec![0.8_f64; n];
            let rel = space::Relaxed::new(rel_vals);
            let rens =
                super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
            assert!(
                rens.is_some(),
                "RENS must propagate incrementally and solve n={n}"
            );

            // Incumbent has suboptimal pair choice (0, 1) on last pair, RINS with 0.8 relaxation
            // must also back off conflicts and improve incumbent cleanly.
            let mut inc = Vec::with_capacity(n);
            for i in 0..n {
                inc.push(if i % 2 == 1 {
                    number::Rational::one()
                } else {
                    number::Rational::zero()
                });
            }
            let rins = super::run_rins(&km, &rel, &inc, &heur_pol, &lp_pol, None, &mut clk)
                .expect("rins ok");
            assert!(
                rins.is_some(),
                "RINS must propagate incrementally and improve n={n}"
            );
        }
    }

    #[test]
    fn strict_cutoff_rows_step_one_even_when_objective_grid_is_none() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let cont = b.add_continuous(0_i64, 5_i64).expect("cont");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        // Include continuous variable in objective so problem builder leaves `level0.grid == None`,
        // while all level coefficients and offset are still exact integers.
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 5_i64), (cont, 2_i64)],
            4_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        assert!(km.levels().first().is_some_and(|l| l.grid.is_none()));

        // Incumbent [0, 1, 0] has objective 4 + 5 = 9 (shifted = 5).
        // Strict cutoff row must enforce 3*x0 + 5*x1 + 2*cont <= 4 (step = 1).
        let inc_obj = number::Rational::from(9_i64);
        let rows = super::build_strict_cutoff_rows(&km, &inc_obj);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows.first().map(|r| r.range),
            Some(milp_core::domain::Range::AtMost(4))
        );
    }

    #[test]
    fn try_commit_fixing_continues_without_propagation_when_budget_expired() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let km_arc = std::sync::Arc::new(km.clone());
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut prop = crate::kernel::propagation::Propagation::new(km_arc);
        let mut trial_trail = crate::kernel::trail::Trail::from_model(&km);
        let mut prop_active = false;
        let mut prop_spent = 0_u64;
        let mut ctx = super::TrialPropCtx {
            trial_trail: &mut trial_trail,
            prop: &mut prop,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            prop_active: &mut prop_active,
            prop_budget: 0,
            prop_spent: &mut prop_spent,
            clock: &mut clk,
        };

        let committed = super::try_commit_fixing(&mut ctx, x0, 1);
        assert_eq!(committed, Some(true));
        assert_eq!(
            ctx.trial_trail.box_of(x0).and_then(|bx| bx.fixed_value()),
            Some(1)
        );
    }

    #[test]
    fn rens_relaxes_and_retries_when_soft_fixings_cause_presolve_infeasibility() {
        // Construct a coupled 6-variable model where LP relaxation has two integral variables
        // (x4=0, x5=0) and four variables at 0.8 (diff = 0.2 <= 0.25). Coupled parity/implication
        // constraints make soft-fixing x0=1, x1=1 infeasible only after presolve, while dropping
        // the soft fixings yields a feasible sub-MIP!
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let y = b.add_integer(0, 10).expect("y");
        // x0 + x1 <= 1 via 2-step link: y >= 2*x0 + 2*x1, y <= 2 + 10*x2, x2 == 0 -> x0 + x1 <= 1
        // Yet individual propagation before presolve doesn't tighten x1 when x0=1 if we use y + x3!
        b.add_linear(
            [(y, 1_i64), (x0, -3_i64), (x1, -3_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lb");
        b.add_linear(
            [(y, 1_i64), (x2, -10_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ub");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 1_i64),
                (x1, 2_i64),
                (x2, 10_i64),
                (x3, 3_i64),
                (y, 1_i64),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(250);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        // x2 = 0.0 (integral), x0 = 0.8, x1 = 0.8, x3 = 0.2, y = 2.0 (integral)
        let rel = space::Relaxed::new(vec![0.8, 0.8, 0.0, 0.2, 2.0]);
        let res = super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
        assert!(res.is_some());
    }
}
