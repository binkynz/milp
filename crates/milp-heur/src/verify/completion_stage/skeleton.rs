//! Skeleton deduplication, objective ranking, and budgeted LP completion dispatch.

use num_traits::Zero as _;

use milp_core::{clock, problem, util};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, completion, session};
use milp_model::policy;

use super::working;
use crate as heur;
use crate::verify::{self, check, objective};

pub(crate) fn push_unique_skeleton(
    skeletons: &mut Vec<super::PendingSkeleton>,
    cand: super::PendingSkeleton,
    clock: &mut clock::DetClock,
) {
    let cmp_ops = skeletons.len().saturating_mul(cand.values.len().max(1));
    if cmp_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(cmp_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if !skeletons
        .iter()
        .any(|existing| existing.values == cand.values)
    {
        skeletons.push(cand);
    }
}

pub(crate) fn rank_skeletons_by_int_obj(
    km: &model::Model,
    active_slot: usize,
    skeletons: &mut [super::PendingSkeleton],
    clock: &mut clock::DetClock,
) {
    if skeletons.len() <= 1 || active_slot >= km.levels().len() {
        return;
    }
    let cols = km.columns();
    let terms = km.level_terms(active_slot);
    let rank_ops = skeletons.len().saturating_mul(terms.len().max(1));
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(rank_ops.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut keyed: Vec<(num_bigint::BigInt, usize, super::PendingSkeleton)> = skeletons
        .iter()
        .cloned()
        .enumerate()
        .map(|(idx, skel)| {
            let mut int_obj = num_bigint::BigInt::zero();
            for term in terms {
                let c_slot = term.column.slot();
                if cols
                    .get(c_slot)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                    && let Some(&v) = skel.values.get(c_slot)
                    && v != 0
                    && term.coeff != 0
                {
                    int_obj += num_bigint::BigInt::from(term.coeff) * num_bigint::BigInt::from(v);
                }
            }
            (int_obj, idx, skel)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (dst, (_, _, skel)) in skeletons.iter_mut().zip(keyed) {
        *dst = skel;
    }
}

/// Attempts completion on `current_vals`, falling back to `best_partial` when present and
/// distinct from `current_vals`.
pub(crate) fn complete_current_or_partial_i64(
    km: &model::Model,
    current_vals: &[i64],
    best_partial: Option<&[i64]>,
    lp_policy: &policy::LpBridgePolicy,
    target: super::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<super::RuleOutcome, heur::HeurError> {
    let first = complete_or_defer_i64(km, current_vals, lp_policy, target, cancel, clock)?;
    if !matches!(first, super::RuleOutcome::None) {
        return Ok(first);
    }
    if let Some(partial_vals) = best_partial
        && partial_vals != current_vals
    {
        return complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock);
    }

    Ok(super::RuleOutcome::None)
}

/// Certifies `vals` exactly, or completes or defers its LP on mixed models. An expired frame still
/// certifies, but starts no LP: a mixed point cut off mid-rule seldom has a completion.
pub(crate) fn complete_or_defer_i64(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: super::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<super::RuleOutcome, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(super::RuleOutcome::None);
    }
    let mixed = objective::has_continuous_columns(km);
    if (mixed && clock.is_frame_expired())
        || !check::found_point_satisfies_integer_rows(km, vals, clock)
    {
        return Ok(super::RuleOutcome::None);
    }
    if !mixed {
        return Ok(
            match check::verify_integer_values_at(
                km,
                vals,
                target.active_slot,
                target.source,
                target.rule,
                clock,
            )? {
                Some(cand) => super::RuleOutcome::Candidate(cand),
                None => super::RuleOutcome::None,
            },
        );
    }
    if target.defer_completion {
        return Ok(super::RuleOutcome::PendingSkeletons(vec![
            super::PendingSkeleton {
                values: vals.to_vec(),
                source: target.source,
                rule: target.rule,
                active_slot: target.active_slot,
            },
        ]));
    }

    Ok(
        match verify::complete_and_verify_target(km, vals, lp_policy, target, cancel, clock)? {
            Some(cand) => super::RuleOutcome::Candidate(cand),
            None => super::RuleOutcome::None,
        },
    )
}

/// Inputs of one skeleton completion attempt.
pub(crate) struct SkeletonCompletionCtx<'a> {
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
    /// Caller's working LP, re-solved warm when present.
    pub(crate) live_lp: Option<&'a mut session::LpSession>,
    /// Basis an earlier expired attempt on this skeleton reached.
    pub(crate) warm: Option<&'a verify::CompletionBasis>,
    pub(crate) work_cap: clock::QuantizedCap,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Work a [`complete_pending_skeleton`] attempt spends outside its re-solve, priced before it
/// starts: the fixing scans, and on `live_lp` the hold, a warm basis load and the restore.
pub(crate) fn completion_overhead_sub_ticks(
    km: &model::Model,
    live_lp: Option<&session::LpSession>,
    warm: Option<&verify::CompletionBasis>,
    weights: clock::FamilyWeights,
) -> u64 {
    let ints = km.num_integer_cols();
    let scans = km
        .num_cols()
        .saturating_add(ints)
        .saturating_add(ints.saturating_mul(2));
    let scan_sub = weights.charge_for(clock::CounterFamily::Scan, util::sat_u64(scans));
    let lp_sub = match (live_lp, warm) {
        (Some(_), Some(verify::CompletionBasis::Cold(_))) | (None, _) => 0,
        (Some(lp), None) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
        (Some(lp), Some(verify::CompletionBasis::Working(_))) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_mul(2)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
    };
    scan_sub.saturating_add(lp_sub)
}

/// Completes the continuous columns of a deferred integer skeleton.
///
/// With a live LP the integers are fixed on its trail and re-solved warm
/// ([`milp_model::lp_bridge::completion_working::complete_on_working_lp`]); the cold reduced completion runs without one or
/// when the warm vertex cannot be certified.
/// One skeleton completion under way: the integers it fixes and the limits it runs under.
struct CompletionAttempt<'a> {
    km: &'a model::Model,
    active_slot: usize,
    fixed: Vec<(problem::column::Id, i64)>,
    lp_policy: &'a policy::LpBridgePolicy,
    work_cap: clock::QuantizedCap,
    cancel: Option<&'a clock::CancelToken>,
}

/// Status of one completion LP and the basis a later attempt resumes from.
type CompletionSolve = (
    completion::CompletionStatus,
    Option<verify::CompletionBasis>,
);

impl CompletionAttempt<'_> {
    /// Re-solves the caller's working LP with the integers fixed on its trail. `None` leaves the
    /// skeleton to the reduced LP: the warm vertex was not certified, but work remains.
    fn solve_warm(
        &self,
        lp: &mut session::LpSession,
        warm: Option<&basis::BasisState>,
        attempt: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<CompletionSolve>, heur::HeurError> {
        let done = working::run_on_working_lp(
            lp,
            working::WorkingSolveInput {
                km: self.km,
                active_slot: self.active_slot,
                fixed: &self.fixed,
                budget: policy::DetBudget::from_sub_ticks(
                    attempt
                        .budget_remaining_sub_ticks()
                        .unwrap_or(self.work_cap.sub_ticks()),
                ),
                warm,
                cancel: self.cancel,
            },
            attempt.clock_mut(),
        )?;
        let resume_basis = done.resume_basis.map(verify::CompletionBasis::Working);
        if matches!(done.status, completion::CompletionStatus::Undecided)
            && resume_basis.is_none()
            && !attempt.is_expired()
            && !clock::CancelToken::any_cancelled(self.cancel)
        {
            return Ok(None);
        }

        Ok(Some((done.status, resume_basis)))
    }

    /// Solves the reduced LP over the continuous columns.
    fn solve_cold(
        &self,
        warm: Option<&completion::ColdCompletionBasis>,
        attempt: &mut clock::ClockFrame<'_>,
    ) -> Result<CompletionSolve, heur::HeurError> {
        let (_, pivot_cap) = super::completion_budgets(self.km, self.lp_policy, None);
        let work_cap = attempt
            .budget_remaining_sub_ticks()
            .map_or(self.work_cap, clock::QuantizedCap::from_sub_ticks);
        let req = completion::CompletionRequest::new(self.km, &self.fixed, self.lp_policy)
            .with_objective(self.active_slot);
        let done = completion::try_solve_exact_completion_resumable(
            &req,
            completion::CompletionBudget {
                work_cap,
                pivot_cap,
            },
            warm,
            self.cancel,
            attempt.clock_mut(),
        )?;

        Ok((
            done.status,
            done.resume_basis.map(verify::CompletionBasis::Cold),
        ))
    }
}
pub(crate) fn complete_pending_skeleton(
    km: &model::Model,
    skeleton: &super::PendingSkeleton,
    ctx: SkeletonCompletionCtx<'_>,
    clock: &mut clock::DetClock,
) -> Result<verify::SkeletonCompletion, heur::HeurError> {
    let settled = |candidate| verify::SkeletonCompletion {
        candidate,
        end: verify::AttemptEnd::Settled,
        resume_basis: None,
    };
    if skeleton.values.len() != km.num_cols() {
        return Ok(settled(None));
    }
    if !objective::has_continuous_columns(km) {
        return check::verify_integer_values_at(
            km,
            &skeleton.values,
            skeleton.active_slot,
            skeleton.source,
            skeleton.rule,
            clock,
        )
        .map(settled);
    }

    // The attempt frame holds the fixing scan too, so the grant bounds the whole attempt.
    let mut attempt = clock.push_frame(ctx.work_cap);
    let mut fixed = Vec::new();
    for (slot_idx, spec) in km.columns().iter().enumerate() {
        if spec.integrality == problem::column::Integrality::Integer
            && let Some(&val) = skeleton.values.get(slot_idx)
        {
            fixed.push((spec.id, val));
        }
    }

    // One op per column inspected plus one per fixing pushed.
    attempt.clock_mut().record(
        clock::CounterFamily::Scan,
        util::sat_u64(km.num_cols().saturating_add(fixed.len()).max(1)),
    );
    let run = CompletionAttempt {
        km,
        active_slot: skeleton.active_slot,
        fixed,
        lp_policy: ctx.lp_policy,
        work_cap: ctx.work_cap,
        cancel: ctx.cancel,
    };
    let (working_warm, cold_warm) = match ctx.warm {
        Some(verify::CompletionBasis::Working(state)) => (Some(state), None),
        Some(verify::CompletionBasis::Cold(state)) => (None, Some(state)),
        None => (None, None),
    };
    // A reduced-LP basis resumes on the reduced LP only; a working basis needs the live LP.
    let live_lp = ctx.live_lp.filter(|_| cold_warm.is_none());
    let warm_solve = match live_lp {
        Some(lp) => run.solve_warm(lp, working_warm, &mut attempt)?,
        None => None,
    };
    let (status, resume_basis) = match warm_solve {
        Some(solve) => solve,
        None => run.solve_cold(cold_warm, &mut attempt)?,
    };
    let expired = resume_basis.is_some() || attempt.is_expired();
    let _ = attempt.finish();

    let candidate = match status {
        completion::CompletionStatus::OptimalExact { values } => {
            check::verify_rational_candidate_at(
                km,
                None,
                values,
                super::CompletionTarget::new(
                    skeleton.source,
                    skeleton.rule,
                    false,
                    skeleton.active_slot,
                ),
                clock,
            )?
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => None,
    };

    let end = if expired && candidate.is_none() {
        verify::AttemptEnd::Expired
    } else {
        verify::AttemptEnd::Settled
    };

    Ok(verify::SkeletonCompletion {
        candidate,
        end,
        resume_basis,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate::{self as heur, verify::completion_stage};

    /// `x + y >= 1` over two binaries, optionally with a free-standing continuous column.
    fn pair_cover(with_continuous: bool) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        if with_continuous {
            b.add_continuous(0, 9).expect("c");
        }
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
        model::Model::from_problem(&b.build().expect("problem")).expect("model")
    }

    #[test]
    fn point_held_at_expiry_is_certified_but_buys_no_lp_completion() {
        let lp_policy = policy::LpBridgePolicy::default();
        let target = |defer| {
            completion_stage::CompletionTarget::new(
                heur::CandidateSource::Rounding,
                Some(heur::RuleFamily::Shift),
                defer,
                0,
            )
        };
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(1);
        frame.record(clock::CounterFamily::Scan, 1_024);
        assert!(frame.is_expired());

        let pure = pair_cover(false);
        let found = super::complete_current_or_partial_i64(
            &pure,
            &[1, 0],
            None,
            &lp_policy,
            target(false),
            None,
            frame.clock_mut(),
        )
        .expect("found");
        assert!(matches!(
            found,
            completion_stage::RuleOutcome::Candidate(ref c)
                if c.objective == milp_exact::number::Rational::from(1_i64)
        ));
        let broken = super::complete_current_or_partial_i64(
            &pure,
            &[0, 0],
            None,
            &lp_policy,
            target(false),
            None,
            frame.clock_mut(),
        )
        .expect("broken");
        assert!(matches!(broken, completion_stage::RuleOutcome::None));

        let mixed = pair_cover(true);
        for defer in [true, false] {
            let held = super::complete_or_defer_i64(
                &mixed,
                &[1, 0, 0],
                &lp_policy,
                target(defer),
                None,
                frame.clock_mut(),
            )
            .expect("held");
            assert!(matches!(held, completion_stage::RuleOutcome::None));
        }
        let _ = frame.finish();

        let deferred = super::complete_or_defer_i64(
            &mixed,
            &[1, 0, 0],
            &lp_policy,
            target(true),
            None,
            &mut clk,
        )
        .expect("deferred");
        assert!(matches!(
            deferred,
            completion_stage::RuleOutcome::PendingSkeletons(ref list) if list.len() == 1
        ));
    }
}
