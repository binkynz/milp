//! Incumbent-guided large-neighborhood search builders (`RINS`, `Crossover`,
//! `DINS`, `LocalBranching`, and `Proximity`).

use milp_core::{clock, problem, space};
use milp_exact::number;
use milp_model::kernel::{model, structure};
use milp_model::policy;

use super::prop;
use crate as heur;
use crate::neighborhood_util;
use crate::submip;
use crate::verify::{self, completion_stage};

pub(crate) mod sphere;

/// Open integer columns by how far the relaxation is from the incumbent.
#[derive(Default)]
struct RinsCands {
    agreed: Vec<(problem::column::Id, i64)>,
    /// Distance, column, and incumbent value of the others.
    soft: Vec<(f64, problem::column::Id, i64)>,
    total_ints: usize,
}

impl RinsCands {
    fn collect(
        km: &model::Model,
        relaxation: &space::Relaxed,
        incumbent: &[number::Rational],
        clock: &mut clock::DetClock,
    ) -> Self {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut out = Self::default();
        for (c, spec) in km.columns().iter().enumerate() {
            if !super::is_open_integer(spec) {
                continue;
            }
            out.total_ints = out.total_ints.saturating_add(1);
            let inc_val = incumbent.get(c).and_then(verify::rational_to_i64);
            let rx = relaxation.value(spec.id).filter(|rx| rx.is_finite());
            let (Some(inc_val), Some(rx)) = (inc_val, rx) else {
                continue;
            };
            let diff = (rx - (inc_val as f64)).abs();
            if diff <= 1e-6 {
                out.agreed.push((spec.id, inc_val));
            } else {
                out.soft.push((diff, spec.id, inc_val));
            }
        }

        out
    }
}

pub(crate) fn run_rins_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    incumbent: &[number::Rational],
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || ctx.heur_policy.submip.rins_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let RinsCands {
        agreed,
        mut soft,
        total_ints,
    } = RinsCands::collect(km, relaxation, incumbent, clock);
    if total_ints <= 1 {
        return Ok(submip::SubMipOutcome::default());
    }
    let Some(st) = completion_stage::structure_or_extract(km, ctx.structure, clock) else {
        return Ok(submip::SubMipOutcome::default());
    };
    let Some(mut trial) = prop::TrialFixings::start(km, &st, &ctx, cancel, clock)? else {
        return Ok(submip::SubMipOutcome::default());
    };
    if !trial.fix_all(agreed, clock)? {
        return Ok(submip::SubMipOutcome::default());
    }
    let target = prop::fixing_target(total_ints, &ctx.heur_policy.submip);
    if trial.free_ints() > 1 && trial.fixed.len() < target {
        neighborhood_util::record_sort_ops(soft.len(), clock);
        soft.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (diff, col, inc_val) in soft {
            if diff > super::MAX_COMPATIBLE_ROUND_DIFF || !trial.wants_more(target, clock) {
                break;
            }
            trial.fix(col, inc_val, clock)?;
        }
    }
    if trial.fixed.is_empty() || trial.free_ints() == 0 {
        return Ok(submip::SubMipOutcome::default());
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, ctx.active_slot, incumbent);
    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    let spec = submip::SubMipSpec {
        fixed_integers: trial.fixed,
        tightened_bounds,
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: ctx.active_slot,
        stop_mode: submip::SubMipStopMode::ContinueImproving,
    };
    let extras = ctx.extras(&[], submip::SubMipSearchMode::Optimality);

    ctx.solve(km, &spec, extras, cancel, clock)
}

/// Integer columns where both points agree, and the number of all integer columns.
fn agreed_candidates(
    km: &model::Model,
    st: &structure::Structure,
    abs_costs: &[u64],
    best: &[number::Rational],
    partner: &[number::Rational],
) -> (Vec<super::SafetyCand>, usize) {
    let mut agreed = Vec::new();
    let mut total_ints = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let value_in = |point: &[number::Rational]| point.get(c).and_then(verify::rational_to_i64);
        if let Some(val) = value_in(best)
            && value_in(partner) == Some(val)
        {
            let cost = abs_costs.get(c).copied().unwrap_or(0);
            let locks = super::restricting_locks(spec, val, st.locks.get(spec.id));
            agreed.push((cost > 0, locks, cost, spec.id, val));
        }
    }

    (agreed, total_ints)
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
    let Some(st) = completion_stage::structure_or_extract(km, ctx.structure, clock) else {
        return Ok(submip::SubMipOutcome::default());
    };
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let (mut agreed_cands, total_ints) = agreed_candidates(km, &st, &abs_costs, best, partner);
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
