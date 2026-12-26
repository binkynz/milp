//! Relaxation Enforced Neighborhood Search (`RENS`) builder.

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::{model, structure};
use milp_model::policy;

use super::prop;
use crate as heur;
use crate::neighborhood_util;
use crate::submip;
use crate::verify::{self, completion_stage};

/// A column whose relaxation value is fractional.
struct FractionalCand {
    diff: f64,
    cost: u64,
    col: problem::column::Id,
    rounded: i64,
    floor: i64,
    ceil: i64,
}

/// Open integer columns of the model by their relaxation value.
#[derive(Default)]
struct RensCands {
    integral: Vec<super::SafetyCand>,
    fractional: Vec<FractionalCand>,
    total_ints: usize,
}

impl RensCands {
    fn collect(
        km: &model::Model,
        relaxation: &space::Relaxed,
        abs_costs: &[u64],
        clock: &mut clock::DetClock,
    ) -> Self {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut out = Self::default();
        for spec in km.columns().iter().filter(|s| super::is_open_integer(s)) {
            out.total_ints = out.total_ints.saturating_add(1);
            let Some(rx) = relaxation.value(spec.id).filter(|rx| rx.is_finite()) else {
                continue;
            };
            let in_box = |x: f64| verify::round_f64_in_box(spec.lower, spec.upper, x);
            let diff = (rx - rx.round()).abs();
            let rounded = in_box(rx.round());
            let cost = abs_costs.get(spec.id.slot()).copied().unwrap_or(0);
            if diff <= 1e-6 {
                out.integral.push((cost > 0, 0, cost, spec.id, rounded));
            } else {
                let floor = in_box(rx.floor());
                out.fractional.push(FractionalCand {
                    diff,
                    cost,
                    col: spec.id,
                    rounded,
                    floor,
                    ceil: in_box(rx.ceil()).max(floor),
                });
            }
        }

        out
    }

    /// Orders the integral columns for fixing: safest first while no incumbent is known,
    /// costliest first otherwise.
    fn sort_integral(
        &mut self,
        km: &model::Model,
        st: &structure::Structure,
        discovery: bool,
        clock: &mut clock::DetClock,
    ) {
        if !discovery {
            neighborhood_util::record_sort_ops(self.integral.len(), clock);
            self.integral
                .sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));
            return;
        }
        for (_, locks, _, col, val) in &mut self.integral {
            if let Some(spec) = km.columns().get(col.slot()) {
                *locks = super::restricting_locks(spec, *val, st.locks.get(*col));
            }
        }
        super::sort_safety_cands(&mut self.integral, clock);
    }
}

pub(crate) fn run_rens_with_context(
    km: &model::Model,
    relaxation: &space::Relaxed,
    ctx: super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || ctx.heur_policy.submip.rens_enabled == policy::Switch::Off
    {
        return Ok(submip::SubMipOutcome::default());
    }

    let abs_costs = neighborhood_util::compute_abs_costs(km, ctx.active_slot, clock);
    let mut cands = RensCands::collect(km, relaxation, &abs_costs, clock);
    if cands.total_ints <= 1 {
        return Ok(submip::SubMipOutcome::default());
    }
    let Some(st) = completion_stage::structure_or_extract(km, ctx.structure, clock) else {
        return Ok(submip::SubMipOutcome::default());
    };
    let Some(mut trial) = prop::TrialFixings::start(km, &st, &ctx, cancel, clock)? else {
        return Ok(submip::SubMipOutcome::default());
    };

    let discovery = ctx.incumbent_state.is_absent();
    cands.sort_integral(km, &st, discovery, clock);
    let integral = cands.integral.iter().map(|&(.., col, val)| (col, val));
    if !trial.fix_all(integral, clock)? {
        return Ok(submip::SubMipOutcome::default());
    }
    let has_no_cost = |&(col, _): &(problem::column::Id, i64)| {
        abs_costs.get(col.slot()).copied().unwrap_or(0) == 0
    };
    let mut ladder = RelaxationLadder {
        discovery,
        hard_fixed_len: trial.fixed.len(),
        zero_cost_hard_len: trial
            .fixed
            .iter()
            .rposition(has_no_cost)
            .map_or(0, |last| last.saturating_add(1)),
        base_tightened_len: 0,
        opened_intervals: false,
    };
    let target = prop::fixing_target(cands.total_ints, &ctx.heur_policy.submip);
    round_fractional(&mut trial, &mut cands.fractional, target, clock)?;

    let mut tightened_bounds = Vec::new();
    super::append_local_box_tightenings(km, ctx.local_boxes, &mut tightened_bounds);
    ladder.base_tightened_len = tightened_bounds.len();
    tighten_fractional(
        &mut trial,
        &cands.fractional,
        &mut tightened_bounds,
        cancel,
        clock,
    )?;
    if trial.free_ints() == 0 {
        return complete_settled_trial(km, &st, &trial, &ctx, cancel, clock);
    }
    if trial.fixed.is_empty() && tightened_bounds.is_empty() {
        return Ok(submip::SubMipOutcome::default());
    }

    let (stop_mode, search_mode) = if discovery {
        (
            submip::SubMipStopMode::StopOnFirst,
            submip::SubMipSearchMode::FeasibilityFirst,
        )
    } else {
        (
            submip::SubMipStopMode::ContinueImproving,
            submip::SubMipSearchMode::Optimality,
        )
    };
    let spec = submip::SubMipSpec {
        fixed_integers: trial.fixed,
        tightened_bounds,
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rens,
        rule: Some(heur::RuleFamily::Rens),
        active_slot: ctx.active_slot,
        stop_mode,
    };

    ladder.solve(km, spec, &ctx, search_mode, cancel, clock)
}

/// Fixes the fractional columns closest to an integer until `target` columns are fixed. Runs only
/// while fixings are propagated.
fn round_fractional(
    trial: &mut prop::TrialFixings<'_>,
    cands: &mut [FractionalCand],
    target: usize,
    clock: &mut clock::DetClock,
) -> Result<(), heur::HeurError> {
    if !trial.is_propagating() || trial.free_ints() <= 1 || trial.fixed.len() >= target {
        return Ok(());
    }
    cands.sort_by(|a, b| {
        a.diff
            .total_cmp(&b.diff)
            .then_with(|| b.cost.cmp(&a.cost))
            .then_with(|| a.col.cmp(&b.col))
    });
    for cand in cands {
        if !trial.is_propagating() || !trial.wants_more(target, clock) {
            break;
        }
        trial.fix(cand.col, cand.rounded, clock)?;
    }

    Ok(())
}

/// Tightens the columns still open to the two integers around their relaxation value.
fn tighten_fractional(
    trial: &mut prop::TrialFixings<'_>,
    cands: &[FractionalCand],
    tightened_bounds: &mut Vec<(problem::column::Id, domain::Side, i64)>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(), heur::HeurError> {
    for &FractionalCand {
        col, floor, ceil, ..
    } in cands
    {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(cbox) = trial.trail().box_of(col) else {
            continue;
        };
        if cbox.fixed_value().is_some() || (floor == ceil && trial.free_ints() <= 1) {
            continue;
        }
        let new_lower = (cbox.lower.finite().is_none_or(|lo| floor > lo)).then_some(floor);
        let new_upper = (cbox.upper.finite().is_none_or(|hi| ceil < hi)).then_some(ceil);
        if new_lower.is_none() && new_upper.is_none() {
            continue;
        }
        if trial.tighten(col, new_lower, new_upper, clock)? {
            tightened_bounds.extend(new_lower.map(|lo| (col, domain::Side::Lower, lo)));
            tightened_bounds.extend(new_upper.map(|hi| (col, domain::Side::Upper, hi)));
        }
    }

    Ok(())
}

/// Completes the point of a trial that fixed every integer column, without a sub-MIP.
fn complete_settled_trial(
    km: &model::Model,
    st: &structure::Structure,
    trial: &prop::TrialFixings<'_>,
    ctx: &super::SubMipContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let vals: Vec<i64> = km
        .columns()
        .iter()
        .map(|cs| {
            trial.trail().box_of(cs.id).map_or(0, |b| {
                verify::initial_integer_seed_in_box(&b, 0, st.locks.get(cs.id))
            })
        })
        .collect();
    let lp_work = |clock: &clock::DetClock| {
        (
            clock.family_count(clock::CounterFamily::Engine),
            clock.family_count(clock::CounterFamily::Factorisation),
        )
    };
    let before = lp_work(clock);
    let candidate = verify::complete_and_verify_target(
        km,
        &vals,
        ctx.lp_policy,
        completion_stage::CompletionTarget::new(
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
            false,
            ctx.active_slot,
        ),
        cancel,
        clock,
    )?;

    Ok(submip::SubMipOutcome {
        candidate,
        lp_solves: u64::from(lp_work(clock) != before),
        presolve_infeasible: false,
        ..Default::default()
    })
}

/// Wider and wider versions of a RENS sub-MIP, for when presolve proves one infeasible.
struct RelaxationLadder {
    /// Whether no incumbent is known.
    discovery: bool,
    /// Fixings of columns that are integral in the relaxation; the later ones were rounded.
    hard_fixed_len: usize,
    /// Prefix of those that ends at the last column without a cost.
    zero_cost_hard_len: usize,
    /// Tightenings of the local boxes, which precede those of the fractional columns.
    base_tightened_len: usize,
    /// Whether the fractional columns got their full boxes back.
    opened_intervals: bool,
}

impl RelaxationLadder {
    /// Solves `spec`, widening it while presolve proves it infeasible. With an incumbent it allows
    /// one rollback, from speculative rounding to the hard-integral fixings, and avoids wider
    /// sub-MIPs that near the full model.
    fn solve(
        &mut self,
        km: &model::Model,
        mut spec: submip::SubMipSpec,
        ctx: &super::SubMipContext<'_>,
        search_mode: submip::SubMipSearchMode,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        let extras = ctx.extras(&[], search_mode);
        let mut out = ctx.solve(km, &spec, extras, cancel, clock)?;
        let max_retries = if self.discovery { 3 } else { 1 };
        for _ in 0..max_retries {
            if out.candidate.is_some()
                || !out.presolve_infeasible
                || clock.is_frame_expired()
                || clock::CancelToken::any_cancelled(cancel)
                || !self.widen(&mut spec)
            {
                break;
            }
            let mut retry = ctx.solve(km, &spec, extras, cancel, clock)?;
            retry.lp_solves = retry.lp_solves.saturating_add(out.lp_solves);
            out = retry;
        }

        Ok(out)
    }

    /// Drops the least certain restrictions of `spec`. Returns `false` when none can go or nothing
    /// would be left.
    fn widen(&mut self, spec: &mut submip::SubMipSpec) -> bool {
        let fixed = spec.fixed_integers.len();
        if fixed > self.hard_fixed_len {
            spec.fixed_integers.truncate(self.hard_fixed_len);
        } else if !self.discovery {
            return false;
        } else if self.zero_cost_hard_len > 0 && fixed > self.zero_cost_hard_len {
            spec.fixed_integers.truncate(self.zero_cost_hard_len);
        } else if !self.opened_intervals && spec.tightened_bounds.len() > self.base_tightened_len {
            self.opened_intervals = true;
            spec.tightened_bounds.truncate(self.base_tightened_len);
        } else if fixed > 1 {
            self.opened_intervals = true;
            spec.fixed_integers.truncate(fixed / 2);
        } else {
            return false;
        }

        !spec.fixed_integers.is_empty() || !spec.tightened_bounds.is_empty()
    }
}
