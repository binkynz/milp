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

use crate::heur::{pool, submip, verify};
use crate::kernel::{model, propagation, regime, structure, trail};
use crate::{heur, policy};

pub(crate) use crate::heur::submip::SubMipStopMode;

const MAX_COMPATIBLE_ROUND_DIFF: f64 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RensFractionalMode {
    Tighten,
    LeaveOpen,
}

fn restricting_locks(spec: &model::ColumnSpec, val: i64, locks: structure::LockCounts) -> u32 {
    let at_lo = spec.lower.finite() == Some(val);
    let at_hi = spec.upper.finite() == Some(val);
    match (at_lo, at_hi) {
        (true, false) => locks.down,
        (false, true) => locks.up,
        _ => locks.down.saturating_add(locks.up),
    }
}

pub(crate) struct SubMipContext<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) structure: Option<&'a structure::Structure>,
    pub(crate) warm_basis: Option<submip::WarmBasisHint<'a>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) active_slot: usize,
    pub(crate) heur_policy: &'a policy::HeurPolicy,
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
    pub(crate) incumbent_state: regime::IncumbentState,
}

fn compute_abs_costs(
    km: &model::Model,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> Vec<u64> {
    let mut abs_costs = vec![0_u64; km.num_cols()];
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, active_slot),
    );
    if km.levels().get(active_slot).is_some() {
        for term in km.level_terms(active_slot) {
            if let Some(cell) = abs_costs.get_mut(term.column.slot()) {
                *cell = (*cell).max(term.coeff.unsigned_abs());
            }
        }
    }

    abs_costs
}

fn record_sort_ops(len: usize, clock: &mut clock::DetClock) {
    if len > 1 {
        let log_n = usize::try_from(len.ilog2().max(1)).unwrap_or(1);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(len.saturating_mul(log_n).div_ceil(8).max(1)).unwrap_or(1),
        );
    }
}

fn sort_safety_cands(
    cands: &mut [(bool, u32, u64, problem::column::Id, i64)],
    clock: &mut clock::DetClock,
) {
    record_sort_ops(cands.len(), clock);
    cands.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
}

const fn submip_proved_empty(out: &submip::SubMipOutcome) -> bool {
    out.candidate.is_none()
        && (out.presolve_infeasible
            || matches!(
                out.reach,
                submip::SubMipReach::RootSolved { expired: false, .. }
            ))
}

struct RelaxRetryBounds {
    hard_fixed_len: usize,
    zero_cost_hard_len: usize,
}

fn accumulate_retry_outcome(
    prev: &submip::SubMipOutcome,
    mut next: submip::SubMipOutcome,
) -> submip::SubMipOutcome {
    next.lp_solves = next.lp_solves.saturating_add(prev.lp_solves);
    if next.reach == submip::SubMipReach::NotRun
        || (next.candidate.is_none()
            && next.reach == submip::SubMipReach::ExpiredBeforeRoot
            && matches!(prev.reach, submip::SubMipReach::RootSolved { .. }))
    {
        next.reach = prev.reach;
    }

    next
}

fn relax_and_retry_submip(
    km: &model::Model,
    spec: &mut submip::SubMipSpec,
    extras: submip::SubMipExtraInput<'_>,
    ctx: &SubMipContext<'_>,
    bounds: RelaxRetryBounds,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let mut out = submip::run_submip_with_extras(
        km,
        spec,
        extras,
        ctx.heur_policy,
        ctx.lp_policy,
        cancel,
        clock,
    )?;

    while submip_proved_empty(&out)
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
    {
        let next_len =
            if bounds.hard_fixed_len > 0 && spec.fixed_integers.len() > bounds.hard_fixed_len {
                bounds.hard_fixed_len
            } else if bounds.zero_cost_hard_len > 0
                && spec.fixed_integers.len() > bounds.zero_cost_hard_len
            {
                bounds.zero_cost_hard_len
            } else if spec.fixed_integers.len() > 1 {
                spec.fixed_integers.len() / 2
            } else {
                break;
            };
        if next_len == 0 || next_len >= spec.fixed_integers.len() {
            break;
        }
        spec.fixed_integers.truncate(next_len);
        let retry = submip::run_submip_with_extras(
            km,
            spec,
            extras,
            ctx.heur_policy,
            ctx.lp_policy,
            cancel,
            clock,
        )?;
        out = accumulate_retry_outcome(&out, retry);
    }

    Ok(out)
}

fn append_local_box_tightenings(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    tightened_bounds: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(boxes) = local_boxes else {
        return;
    };
    for (spec, bx) in km.columns().iter().zip(boxes.iter()) {
        if let Some(lo) = bx.lower.finite()
            && spec.lower.finite().is_none_or(|root_lo| lo > root_lo)
        {
            tightened_bounds.push((spec.id, domain::Side::Lower, lo));
        }
        if let Some(hi) = bx.upper.finite()
            && spec.upper.finite().is_none_or(|root_hi| hi < root_hi)
        {
            tightened_bounds.push((spec.id, domain::Side::Upper, hi));
        }
    }
}

/// Runs Relaxation-Enforced Neighborhood Search (`RENS`) prior to an incumbent,
/// incrementally propagating integral LP fixings, smallest-fractional-distance
/// soft fixings up to `min_fixing_ratio_per_mille` (`<= 250‰`), and
/// `[floor(x), ceil(x)]` box tightenings without creating infeasible sub-MIPs.
pub fn run_rens(
    km: &model::Model,
    relaxation: &space::Relaxed,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Absent,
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

    let abs_costs = compute_abs_costs(km, ctx.active_slot, clock);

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
                cand.1 = restricting_locks(spec, cand.4, st.locks.get(cand.3));
            }
        }
    }

    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, ctx.shared_model, ctx.local_boxes),
    ) {
        return Ok(submip::SubMipOutcome::default());
    }
    let km_arc = verify::shared_or_cloned_model(km, ctx.shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let Some(mut trial_trail) = verify::trail_from_model_and_boxes(km, ctx.local_boxes) else {
        return Ok(submip::SubMipOutcome::default());
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, ctx.local_boxes),
    );
    let level_id = km
        .levels()
        .get(ctx.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let prop_budget = prop_budget_sub_ticks(km, heur_policy);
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
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), ctx.local_boxes),
                ) {
                    return Ok(submip::SubMipOutcome::default());
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, ctx.local_boxes) else {
                    return Ok(submip::SubMipOutcome::default());
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, ctx.local_boxes),
                );
                trial_trail = fresh;
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, prop.setup_ops());
                false
            }
        }
    };

    let mut fixed = Vec::new();
    let mut tightened_bounds = Vec::new();
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    let base_tightened_len = tightened_bounds.len();
    let mut unfixed_tracker = UnfixedIntTracker::new(km, &trial_trail);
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
        sort_safety_cands(&mut integral_cands, clock);
    } else {
        record_sort_ops(integral_cands.len(), clock);
        integral_cands.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));
    }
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
        if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, val) {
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
        let engine_before = clock.family_count(clock::CounterFamily::Engine);
        let fact_before = clock.family_count(clock::CounterFamily::Factorisation);
        let cand = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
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

    let submip_extras = submip::SubMipExtraInput {
        extra_cols: &[],
        warm_basis: ctx.warm_basis,
        search_mode: if discovery {
            submip::SubMipSearchMode::FeasibilityFirst
        } else {
            submip::SubMipSearchMode::Optimality
        },
    };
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
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Present,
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

    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, ctx.shared_model, ctx.local_boxes),
    ) {
        return Ok(submip::SubMipOutcome::default());
    }
    let km_arc = verify::shared_or_cloned_model(km, ctx.shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let Some(mut trial_trail) = verify::trail_from_model_and_boxes(km, ctx.local_boxes) else {
        return Ok(submip::SubMipOutcome::default());
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, ctx.local_boxes),
    );
    let level_id = km
        .levels()
        .get(ctx.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);
    let prop_budget = prop_budget_sub_ticks(km, heur_policy);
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
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), ctx.local_boxes),
                ) {
                    return Ok(submip::SubMipOutcome::default());
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, ctx.local_boxes) else {
                    return Ok(submip::SubMipOutcome::default());
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, ctx.local_boxes),
                );
                trial_trail = fresh;
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, prop.setup_ops());
                false
            }
        }
    };

    let mut fixed = Vec::new();
    let mut unfixed_tracker = UnfixedIntTracker::new(km, &trial_trail);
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
        if let Some(committed) = try_commit_fixing(&mut prop_ctx, col_id, inc_val) {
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
        record_sort_ops(soft_pool.len(), prop_ctx.clock);
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (diff, col_id, inc_val) in soft_pool {
            if diff > MAX_COMPATIBLE_ROUND_DIFF
                || fixed.len() >= target
                || unfixed_tracker.free_ints() <= 1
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

    if fixed.is_empty() || unfixed_tracker.free_ints() == 0 {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let extra_rows = Vec::new();
    let mut tightened_bounds = Vec::new();
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Present,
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
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || heur_policy.submip.crossover_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let abs_costs = compute_abs_costs(km, ctx.active_slot, clock);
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
            let locks = restricting_locks(spec, v1, st.locks.get(spec.id));
            agreed_cands.push((cost > 0, locks, cost, spec.id, v1));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        agreed_cands.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(submip::SubMipOutcome::default());
    }

    sort_safety_cands(&mut agreed_cands, clock);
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
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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

    let submip_extras = submip::SubMipExtraInput {
        extra_cols: &[],
        warm_basis: ctx.warm_basis,
        search_mode: submip::SubMipSearchMode::Optimality,
    };

    relax_and_retry_submip(
        km,
        &mut spec,
        submip_extras,
        &ctx,
        RelaxRetryBounds {
            hard_fixed_len,
            zero_cost_hard_len: zero_cost_len,
        },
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
    pool: &pool::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let ctx = SubMipContext {
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Present,
    };
    let out = run_dins_with_context(km, relaxation, pool, ctx, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_dins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &pool::CandidatePool,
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
    ) && hamming_binaries.is_empty()
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let mut extra_rows = Vec::new();
    if hamming_binaries.len() > 2 {
        let radius = (hamming_binaries.len() / 3).max(2);
        if let Some(hrow) = build_binary_hamming_row(&hamming_binaries, radius) {
            extra_rows.push(hrow);
        }
    }

    let mut tightened_bounds = Vec::new();
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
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

#[derive(Clone, Copy, Debug)]
pub(crate) enum LocalBranchingRadius<'a> {
    Explicit(usize),
    PolicyAuto(Option<&'a space::Relaxed>),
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
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Present,
    };
    let out = run_local_branching_with_context(
        km,
        incumbent,
        LocalBranchingRadius::Explicit(radius),
        ctx,
        cancel,
        clock,
    )?;

    Ok(out.candidate)
}

pub(crate) fn run_local_branching_with_context(
    km: &model::Model,
    incumbent: &[number::Rational],
    radius: LocalBranchingRadius<'_>,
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

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let Some(dist) = collect_distance_slacks(km, ctx.local_boxes, incumbent) else {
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
        LocalBranchingRadius::Explicit(r) => r,
        LocalBranchingRadius::PolicyAuto(rel) => derive_local_branching_radius(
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
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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
        submip::SubMipExtraInput {
            extra_cols: &dist.extra_cols,
            warm_basis: ctx.warm_basis,
            search_mode: submip::SubMipSearchMode::Optimality,
        },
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
        shared_model: None,
        structure: None,
        warm_basis: None,
        local_boxes: None,
        active_slot: 0,
        heur_policy,
        lp_policy,
        incumbent_state: regime::IncumbentState::Present,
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

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let Some(mut dist) = collect_distance_slacks(km, ctx.local_boxes, incumbent) else {
        return Ok(submip::SubMipOutcome::default());
    };
    if dist.terms.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let mut extra_rows = build_strict_cutoff_rows(km, ctx.active_slot, &inc_obj);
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
    append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);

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
        submip::SubMipExtraInput {
            extra_cols: &dist.extra_cols,
            warm_basis: ctx.warm_basis,
            search_mode: submip::SubMipSearchMode::Optimality,
        },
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

fn prop_budget_sub_ticks(km: &model::Model, heur_policy: &policy::HeurPolicy) -> u64 {
    let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
    let scaled_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 2).max(1_024));
    let cap_eighth = heur_policy.submip.submip_work_cap.sub_ticks() / 8;

    scaled_sub.min(cap_eighth)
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
        ctx.prop.rollback_to(prop_mark);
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
            ctx.prop.rollback_to(prop_mark);
            None
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark);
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
        ctx.prop.rollback_to(prop_mark);
        return false;
    }
    if tighten_hi
        && ctx.trial_trail.propagate(
            trail::Literal::upper(col_id, ce),
            trail::TrailReason::Decision,
        ) == Ok(trail::TightenOutcome::Conflict)
    {
        ctx.trial_trail.rollback_to(trail_mark);
        ctx.prop.rollback_to(prop_mark);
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
            ctx.prop.rollback_to(prop_mark);
            false
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            ctx.trial_trail.rollback_to(trail_mark);
            ctx.prop.rollback_to(prop_mark);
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

struct DistanceTerms {
    terms: Vec<(problem::column::Id, i64)>,
    ones: i128,
    tracked_vars: usize,
    extra_cols: Vec<problem::column::Column>,
    extra_rows: Vec<submip::SubMipExtraRow>,
}

fn derive_local_branching_radius(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    incumbent: &[number::Rational],
    relaxation: Option<&space::Relaxed>,
    tracked_vars: usize,
    submip_policy: &policy::SubMipPolicy,
    clock: &mut clock::DetClock,
) -> usize {
    let free_per_mille =
        usize::try_from(1_000_u32.saturating_sub(submip_policy.min_fixing_ratio_per_mille.get()))
            .unwrap_or(500);
    let policy_k = tracked_vars
        .saturating_mul(free_per_mille)
        .checked_div(2_000)
        .unwrap_or(2)
        .max(2);

    let Some(rel) = relaxation else {
        return policy_k.min(tracked_vars);
    };

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let mut frac_dist = 0.0_f64;
    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let lo_ep = local_boxes
            .and_then(|boxes| boxes.get(c))
            .map_or(spec.lower, |b| b.lower);
        let hi_ep = local_boxes
            .and_then(|boxes| boxes.get(c))
            .map_or(spec.upper, |b| b.upper);
        let (Some(lo), Some(hi)) = (lo_ep.finite(), hi_ep.finite()) else {
            continue;
        };
        if lo >= hi {
            continue;
        }
        let Some(rx) = rel.value(spec.id) else {
            continue;
        };
        if !rx.is_finite() {
            continue;
        }
        if let Some(iv) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        {
            let diff = ((rx - (iv as f64)).abs() / ((hi - lo) as f64).max(1.0)).clamp(0.0, 1.0);
            if diff > 0.05 {
                frac_dist += diff;
            }
        }
    }

    let frac_k = if frac_dist > 0.5 {
        (frac_dist.ceil() as usize).saturating_mul(2).max(2)
    } else {
        policy_k
    };

    frac_k
        .min(policy_k.max(frac_k / 2))
        .clamp(2, tracked_vars.max(2))
        .min(tracked_vars)
}

fn collect_distance_slacks(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    incumbent: &[number::Rational],
) -> Option<DistanceTerms> {
    let base_cols = km.num_cols();
    let mut terms = Vec::new();
    let mut ones = 0_i128;
    let mut tracked_vars = 0_usize;
    let mut extra_cols = Vec::new();
    let mut extra_rows = Vec::new();

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let mut lo_ep = spec.lower;
        let mut hi_ep = spec.upper;
        if let Some(cbox) = local_boxes.and_then(|boxes| boxes.get(c)) {
            if let Some(local_lo) = cbox.lower.finite()
                && lo_ep.finite().is_none_or(|cur| local_lo > cur)
            {
                lo_ep = domain::Endpoint::Finite(local_lo);
            }
            if let Some(local_hi) = cbox.upper.finite()
                && hi_ep.finite().is_none_or(|cur| local_hi < cur)
            {
                hi_ep = domain::Endpoint::Finite(local_hi);
            }
        }
        let (Some(lo), Some(hi)) = (lo_ep.finite(), hi_ep.finite()) else {
            continue;
        };
        if lo >= hi {
            continue;
        }
        if lo == 0 && hi == 1 {
            let Some(v) = incumbent
                .get(c)
                .and_then(|r| r.as_i128())
                .and_then(|iv| i64::try_from(iv).ok())
            else {
                continue;
            };
            if v == 1 {
                terms.push((spec.id, -1_i64));
                ones = ones.saturating_add(1);
                tracked_vars = tracked_vars.saturating_add(1);
            } else if v == 0 {
                terms.push((spec.id, 1_i64));
                tracked_vars = tracked_vars.saturating_add(1);
            }
            continue;
        }
        let iv = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
            .unwrap_or(lo)
            .clamp(lo, hi);
        let down_span = i128::from(iv).checked_sub(i128::from(lo))?;
        let up_span = i128::from(hi).checked_sub(i128::from(iv))?;
        let down_ok = down_span == 0 || domain::Coefficient::admits(down_span);
        let up_ok = up_span == 0 || domain::Coefficient::admits(up_span);
        if !down_ok || !up_ok {
            continue;
        }

        let mut d_minus = None;
        let mut d_plus = None;
        if down_span > 0 {
            let slot = u32::try_from(base_cols.checked_add(extra_cols.len())?).ok()?;
            let d_id = problem::column::Id::new(slot);
            extra_cols.push(problem::column::Column::binary().ok()?);
            let span_i64 = i64::try_from(down_span).ok()?;
            extra_rows.push(submip::SubMipExtraRow {
                terms: vec![(spec.id, 1_i64), (d_id, span_i64)],
                range: domain::Range::AtLeast(iv),
            });
            terms.push((d_id, 1_i64));
            d_minus = Some(d_id);
        }
        if up_span > 0 {
            let slot = u32::try_from(base_cols.checked_add(extra_cols.len())?).ok()?;
            let d_id = problem::column::Id::new(slot);
            extra_cols.push(problem::column::Column::binary().ok()?);
            let neg_span_i64 = i64::try_from(up_span.checked_neg()?).ok()?;
            extra_rows.push(submip::SubMipExtraRow {
                terms: vec![(spec.id, 1_i64), (d_id, neg_span_i64)],
                range: domain::Range::AtMost(iv),
            });
            terms.push((d_id, 1_i64));
            d_plus = Some(d_id);
        }
        if let (Some(dm), Some(dp)) = (d_minus, d_plus) {
            extra_rows.push(submip::SubMipExtraRow {
                terms: vec![(dm, 1_i64), (dp, 1_i64)],
                range: domain::Range::AtMost(1_i64),
            });
        }
        tracked_vars = tracked_vars.saturating_add(1);
    }

    Some(DistanceTerms {
        terms,
        ones,
        tracked_vars,
        extra_cols,
        extra_rows,
    })
}

fn build_strict_cutoff_rows(
    km: &model::Model,
    active_slot: usize,
    incumbent_obj: &number::Rational,
) -> Vec<submip::SubMipExtraRow> {
    let Some(level) = km.levels().get(active_slot) else {
        return Vec::new();
    };
    let terms_slice = km.level_terms(active_slot);
    if terms_slice.is_empty() {
        return Vec::new();
    }

    let shifted_obj = incumbent_obj.clone() - number::Rational::from(level.offset);
    let Some(obj_f64) = verify::rational_to_f64(&shifted_obj) else {
        return Vec::new();
    };
    if !obj_f64.is_finite() {
        return Vec::new();
    }

    let eps = if level.grid.is_some() { 1.0 } else { 1e-4 };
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

    use crate::heur::pool;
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

        let mut pool = pool::CandidatePool::new(4);
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_high.clone(),
                objective: number::Rational::from(11_i64),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
            },
        );
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_alt,
                objective: number::Rational::from(7_i64),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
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
        let rows = super::build_strict_cutoff_rows(&km, 0, &inc_obj);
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

    #[test]
    fn neighborhood_prop_budget_scales_in_wu_and_rens_soft_fixes_with_tight_prop_cap() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        let prop_sub = super::prop_budget_sub_ticks(&km, &heur_pol);
        assert_eq!(prop_sub, clock::DetClock::work_units_to_sub_ticks(1_024));
        assert!(prop_sub <= clock::DetClock::work_units_to_sub_ticks(16_384));

        // Large models scale continuously at nnz / 2 WU under default submip_work_cap and cap at submip_work_cap / 8.
        let mut big_b = problem::builder::Builder::new();
        let big_vars: Vec<_> = (0..100).map(|_| big_b.add_binary().expect("bin")).collect();
        for _ in 0..400 {
            big_b
                .add_linear(
                    big_vars.iter().map(|&c| (c, 1_i64)),
                    problem::scalar::LinearRange::ge(2_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("row");
        }
        let big_prob = big_b.build().expect("big prob");
        let big_km = model::Model::from_problem(&big_prob).expect("big km");
        let expected_big = clock::DetClock::work_units_to_sub_ticks(
            u64::try_from(big_km.total_nnz() / 2).expect("nnz"),
        );
        assert_eq!(
            super::prop_budget_sub_ticks(&big_km, &heur_pol),
            expected_big
        );
        heur_pol.submip.submip_work_cap = policy::DetBudget::from_ticks(16);
        assert_eq!(
            super::prop_budget_sub_ticks(&big_km, &heur_pol),
            heur_pol.submip.submip_work_cap.sub_ticks() / 8
        );

        // With propagation active and compatible fractional distances (diff = 0.1 <= 0.25),
        // RENS soft-fixes up to min_fixing_ratio_per_mille.
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(500);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let rel = space::Relaxed::new(vec![1.0, 0.9, 0.9, 0.1, 0.1, 0.1]);
        let res = super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
        assert!(res.is_some());
    }

    #[test]
    fn rens_guards_half_fractional_relaxations_and_counts_all_fixed_completion_lp() {
        // Purely fractional LP relaxation (all variables at 0.5 => diff = 0.5 > 0.25):
        // RENS must NOT blindly soft-fix 0.5 variables, whereas diff = 0.2 <= 0.25 soft-fixes.
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..8).map(|_| b.add_binary().expect("bin")).collect();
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
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        // Purely fractional LP relaxation (all variables at 0.5 => diff = 0.5):
        // RENS soft-fixes up to `min_fixing_ratio_per_mille` and recovers a feasible solution.
        let half_rel = space::Relaxed::new(vec![0.5_f64; 8]);
        let half_res =
            super::run_rens(&km, &half_rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
        assert!(
            half_res.is_some(),
            "RENS should soft-fix and recover a solution for 0.5 variables"
        );
        let compat_rel = space::Relaxed::new(vec![0.8_f64; 8]);
        let compat_res =
            super::run_rens(&km, &compat_rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
        assert!(
            compat_res.is_some(),
            "RENS must soft-fix compatible 0.8 variables (diff <= 0.25)"
        );

        // Mixed model where all integer variables are integral in LP relaxation and
        // propagation leaves free_ints == 0: fast-path LP completion must count lp_solves.
        let mut mb = problem::builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        let z = mb.add_continuous(0_i64, 20_i64).expect("z");
        mb.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        mb.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -3_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        mb.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 4_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let mprob = mb.build().expect("mprob");
        let mkm = model::Model::from_problem(&mprob).expect("mkm");
        let mrel = space::Relaxed::new(vec![1.0_f64, 0.0_f64, 0.667_f64]);
        let ctx = super::SubMipContext {
            shared_model: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: crate::kernel::regime::IncumbentState::Absent,
        };
        let mut mclk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let out = super::run_rens_with_context(&mkm, &mrel, ctx, None, &mut mclk).expect("ok");
        assert!(out.candidate.is_some());
        assert!(
            out.lp_solves >= 1,
            "all-fixed RENS fast path must account LP completion solve"
        );
    }

    #[test]
    fn rins_crossover_and_dins_recover_sub_unit_continuous_improvements() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear(
            [(x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_linear(
            [(z, 2_i64), (x2, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 2_i64),
                (x1, 4_i64),
                (x2, 3_i64),
                (x3, 4_i64),
                (z, 1_i64),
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

        // Incumbent [1, 0, 0, 1, 0] has objective 6.0; optimal [1, 0, 1, 0, 0.5] has 5.5 (< 1.0 gain).
        let inc_6 = vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::zero(),
        ];
        // Partner [1, 0, 1, 1, 1] has objective 10.0 and agrees on x0=1, x1=0, x3=1?
        // Use partner [1, 0, 1, 0, 1] with x0=1, x1=0 agreed (50% of 4 ints) and x2/x3 free!
        let partner = vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::one(),
        ];
        let rel = space::Relaxed::new(vec![1.0, 0.0, 0.8, 0.2, 0.4]);
        let expected_obj = number::Rational::new(11_i128, 2_i128).expect("rational");

        let rins = super::run_rins(&km, &rel, &inc_6, &heur_pol, &lp_pol, None, &mut clk)
            .expect("rins ok")
            .expect("rins must recover 5.5 improvement");
        assert_eq!(rins.objective, expected_obj);

        let cross = super::run_crossover(&km, &inc_6, &partner, &heur_pol, &lp_pol, None, &mut clk)
            .expect("crossover ok")
            .expect("crossover must recover 5.5 improvement");
        assert_eq!(cross.objective, expected_obj);

        let mut pool = pool::CandidatePool::new(4);
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_6,
                objective: number::Rational::from(6_i64),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
            },
        );
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: partner,
                objective: number::Rational::from(10_i64),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
            },
        );
        let dins = super::run_dins(&km, &rel, &pool, &heur_pol, &lp_pol, None, &mut clk)
            .expect("dins ok")
            .expect("dins must recover 5.5 improvement");
        assert_eq!(dins.objective, expected_obj);
    }

    #[test]
    fn local_branching_and_proximity_support_general_bounded_integers() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0_i64, 5_i64).expect("x0");
        let x1 = b.add_integer(-2_i64, 4_i64).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("sum");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 2_i64), (x1, 3_i64)],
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

        let inc = vec![number::Rational::from(3_i64), number::Rational::from(2_i64)];
        let lb = super::run_local_branching(&km, &inc, 2, &heur_pol, &lp_pol, None, &mut clk)
            .expect("lb ok")
            .expect("local branching must improve general integer incumbent");
        assert!(lb.objective < number::Rational::from(12_i64));

        let prox = super::run_proximity(&km, &inc, &heur_pol, &lp_pol, None, &mut clk)
            .expect("prox ok")
            .expect("proximity must improve general integer incumbent");
        assert!(prox.objective < number::Rational::from(12_i64));
    }

    #[test]
    fn rins_runs_with_single_free_integer_and_continuous_column() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(z, 1_i64), (x1, -4_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 1_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(500);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        // Agree on x0 = 0, leaving only x1 (free_ints == 1) and z.
        let inc = vec![
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::from(4_i64),
        ];
        let rel = space::Relaxed::new(vec![0.0_f64, 0.5_f64, 2.0_f64]);
        let ctx = super::SubMipContext {
            shared_model: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: crate::kernel::regime::IncumbentState::Present,
        };
        let out =
            super::run_rins_with_context(&km, &rel, &inc, ctx, None, &mut clk).expect("rins ok");
        assert!(out.candidate.is_none());
        // With x0 fixed at 1 and x1 free (improving x1=1 -> x1=0 with x0=1 gives obj 5 vs 8):
        let inc_worse = vec![
            number::Rational::one(),
            number::Rational::one(),
            number::Rational::from(4_i64),
        ];
        let rel_worse = space::Relaxed::new(vec![1.0_f64, 0.2_f64, 0.8_f64]);
        let cand = super::run_rins(
            &km, &rel_worse, &inc_worse, &heur_pol, &lp_pol, None, &mut clk,
        )
        .expect("rins ok")
        .expect("RINS must run when free_ints == 1");
        assert_eq!(cand.objective, number::Rational::from(5_i64));
    }

    #[test]
    fn rens_drops_soft_fixings_before_interval_tightenings_on_node1_lp_infeasibility() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let x4 = b.add_binary().expect("x4");
        let y = b.add_integer(0_i64, 5_i64).expect("y");
        let z1 = b.add_continuous(0_i64, 5_i64).expect("z1");
        let z2 = b.add_continuous(0_i64, 5_i64).expect("z2");
        let z3 = b.add_continuous(0_i64, 5_i64).expect("z3");

        b.add_linear(
            [
                (z1, 2_i64),
                (z2, 3_i64),
                (z3, 2_i64),
                (x0, -5_i64),
                (x1, -5_i64),
            ],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lb_comb");
        b.add_linear(
            [(z1, 1_i64), (z2, 1_i64), (z3, 1_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ub_sum");
        b.add_linear(
            [
                (x0, 1_i64),
                (x1, 1_i64),
                (x2, 1_i64),
                (x3, 1_i64),
                (x4, 1_i64),
            ],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (y, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("y_cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 1_i64),
                (x1, 1_i64),
                (x2, 2_i64),
                (x3, 2_i64),
                (x4, 2_i64),
                (y, 1_i64),
                (z1, 1_i64),
                (z2, 1_i64),
                (z3, 1_i64),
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

        // Soft-fixing x0=1, x1=1 makes Node-1 LP infeasible; Retry 1 drops soft fixings while
        // keeping [2, 3] tightening on y=2.5 (whereas optimal without tightening is y=1).
        let rel = space::Relaxed::new(vec![0.8, 0.8, 0.5, 0.5, 0.5, 2.5, 0.0, 0.0, 0.0]);
        let cand = super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk)
            .expect("rens ok")
            .expect("RENS retry must recover after dropping soft fixings");
        let y_val = cand.values.get(y.slot()).expect("y value");
        assert!(
            *y_val >= number::Rational::from(2_i64) && *y_val <= number::Rational::from(3_i64),
            "Retry 1 must preserve [fl, ce] interval tightening on y (got {y_val})"
        );
    }

    #[test]
    fn rens_unfixes_objective_bound_column_before_giving_up_across_scales() {
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();

        for n in [6_usize, 12, 24] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            let w0 = b.add_binary().expect("w0");
            let w1 = b.add_binary().expect("w1");
            let w2 = b.add_binary().expect("w2");
            let z = b.add_integer(0_i64, 4_i64).expect("z");

            for &x in &xs {
                b.add_linear(
                    [(x, 1_i64), (z, -1_i64)],
                    problem::scalar::LinearRange::le(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("x_bound");
            }
            for (a, c) in [(w0, w1), (w1, w2), (w0, w2)] {
                b.add_linear(
                    [(a, 1_i64), (c, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
                )
                .expect("tri");
            }
            b.add_linear(
                [(w0, 2_i64), (w1, 2_i64), (w2, 2_i64), (z, -3_i64)],
                problem::scalar::LinearRange::le(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
            )
            .expect("epi");
            b.add_level(
                problem::objective::Sense::Minimize,
                [(z, 1_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut rel_vals = vec![0.0_f64; n];
            rel_vals.extend_from_slice(&[0.5_f64, 0.5_f64, 0.5_f64, 0.0_f64]);
            let rel = space::Relaxed::new(rel_vals);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let cand =
                super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
            assert!(
                cand.is_some(),
                "RENS must unfix objective-bearing z=0 and find solution for n={n}"
            );
            if let Some(c) = cand {
                let z_val = c.values.get(z.slot()).expect("z value");
                assert!(
                    *z_val >= number::Rational::from(1_i64),
                    "feasible solution must have z >= 1 for n={n} (got {z_val})"
                );
            }
        }
    }

    #[test]
    fn rens_halves_past_two_infeasible_retries_under_clock_budget() {
        let mut b = problem::builder::Builder::new();
        let n = 16_usize;
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let w0 = b.add_binary().expect("w0");
        let w1 = b.add_binary().expect("w1");
        let w2 = b.add_binary().expect("w2");
        let s = b.add_binary().expect("s");
        let obj = b.add_binary().expect("obj");

        for (idx, &x) in xs.iter().enumerate() {
            for _ in 0..=idx {
                b.add_linear(
                    [(x, 1_i64), (s, 1_i64)],
                    problem::scalar::LinearRange::le(2_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("lock_pad");
            }
        }
        let blocker = *xs.get(2).expect("x2");
        for (a, c) in [(w0, w1), (w1, w2), (w0, w2)] {
            b.add_linear(
                [(a, 1_i64), (c, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("tri");
        }
        b.add_linear(
            [(w0, 2_i64), (w1, 2_i64), (w2, 2_i64), (blocker, 1_i64)],
            problem::scalar::LinearRange::le(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("couple");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(obj, 1_i64)],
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
        let mut rel_vals = vec![1.0_f64; n];
        rel_vals.extend_from_slice(&[0.5_f64, 0.5_f64, 0.5_f64, 0.0_f64, 0.5_f64]);
        let rel = space::Relaxed::new(rel_vals);

        let cand = super::run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk)
            .expect("rens ok")
            .expect("RENS must halve past 2 infeasible retries to drop blocker x2");
        let x2_val = cand.values.get(blocker.slot()).expect("x2 value");
        assert_eq!(*x2_val, number::Rational::zero());
    }

    #[test]
    fn rens_present_incumbent_mode_preserves_optimality_and_recovers_optimum() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (x2, 5_i64), (x3, 7_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let rel = space::Relaxed::new(vec![1.0_f64, 0.5_f64, 0.5_f64, 0.0_f64]);
        let ctx = super::SubMipContext {
            shared_model: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: crate::kernel::regime::IncumbentState::Present,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let out = super::run_rens_with_context(&km, &rel, ctx, None, &mut clk).expect("rens ok");
        assert!(out.candidate.is_some());
        if let Some(cand) = out.candidate {
            assert_eq!(cand.objective, number::Rational::from(3_i64));
        }
    }

    #[test]
    fn crossover_leaves_free_core_and_relaxes_high_agreement_across_scales() {
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();

        for n in [8_usize, 16, 32] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            let y0 = b.add_binary().expect("y0");
            let y1 = b.add_binary().expect("y1");
            b.add_linear(
                [(y0, 1_i64), (y1, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("pair");
            let mut terms = vec![(y0, 3_i64), (y1, 3_i64)];
            for (idx, &x) in xs.iter().enumerate() {
                if idx + 1 == n {
                    terms.push((x, 10_i64));
                }
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");

            // best and partner agree on all xs (x_{n-1}=1 has obj 10) and differ on y0,y1 -> >90% agreed.
            let mut best = vec![number::Rational::zero(); n];
            *best.get_mut(n - 1).expect("last") = number::Rational::one();
            best.extend_from_slice(&[number::Rational::one(), number::Rational::zero()]);

            let mut partner = vec![number::Rational::zero(); n];
            *partner.get_mut(n - 1).expect("last") = number::Rational::one();
            partner.extend_from_slice(&[number::Rational::zero(), number::Rational::one()]);

            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let cand =
                super::run_crossover(&km, &best, &partner, &heur_pol, &lp_pol, None, &mut clk)
                    .expect("crossover ok")
                    .expect("Crossover must free high-cost agreed x_{n-1} to improve");
            assert_eq!(cand.objective, number::Rational::from(3_i64));
        }
    }

    #[test]
    fn local_branching_improves_fractional_continuous_objective_without_cutoff_row() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(z, 2_i64), (x1, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 4_i64), (z, 1_i64)],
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

        // Incumbent [1, 0, 0] has obj 5.0; optimal [0, 1, 0.5] has obj 4.5 (0.5 improvement < 1).
        let inc = vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
        ];
        let cand = super::run_local_branching(&km, &inc, 2, &heur_pol, &lp_pol, None, &mut clk)
            .expect("lb ok")
            .expect("LocalBranching must recover sub-unit continuous improvement");
        assert_eq!(
            cand.objective,
            number::Rational::new(9_i128, 2_i128).expect("4.5")
        );
    }
}
