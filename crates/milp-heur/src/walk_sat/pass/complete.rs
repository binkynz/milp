//! Verification, LP completion, and skeleton recording helpers for walk passes.

use milp_core::clock;
use milp_model::kernel::model;
use milp_model::policy;

use super::super::guard;
use crate::{self as heur, verify};

/// Certifies the full walk point first; the LP completion then only improves the objective,
/// so a capped completion cannot discard a feasible point.
pub(super) fn verify_then_complete_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::CompletionOutcome, heur::HeurError> {
    let direct = verify::check::verify_full_i64_point_at(km, vals, target, clock)?;
    if let Some(d) = direct.as_ref()
        && clock.is_frame_expired()
    {
        return Ok(verify::CompletionOutcome::Candidate(d.clone()));
    }
    let completed =
        verify::complete_and_verify_outcome(km, vals, lp_policy, target, cancel, clock)?;

    Ok(match (direct, completed) {
        (Some(d), verify::CompletionOutcome::Candidate(c)) => {
            verify::CompletionOutcome::Candidate(if c.objective < d.objective { c } else { d })
        }
        (Some(d), verify::CompletionOutcome::Infeasible | verify::CompletionOutcome::Undecided) => {
            verify::CompletionOutcome::Candidate(d)
        }
        (None, outcome) => outcome,
    })
}

/// Completes or defers a walk skeleton (see [`verify_then_complete_outcome`]).
pub(super) fn complete_walk_skeleton_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(verify::completion_stage::RuleOutcome, bool), heur::HeurError> {
    if !verify::has_continuous_columns(km) {
        return Ok((
            verify::completion_stage::skeleton::complete_or_defer_i64(
                km, vals, lp_policy, target, cancel, clock,
            )?,
            false,
        ));
    }
    if target.defer_completion {
        if let Some(direct) = verify::check::verify_full_i64_point_at(km, vals, target, clock)? {
            return Ok((
                verify::completion_stage::RuleOutcome::Candidate(direct),
                false,
            ));
        }
        return Ok((
            verify::completion_stage::skeleton::complete_or_defer_i64(
                km, vals, lp_policy, target, cancel, clock,
            )?,
            false,
        ));
    }

    Ok(
        match verify_then_complete_outcome(km, vals, lp_policy, target, cancel, clock)? {
            verify::CompletionOutcome::Candidate(cand) => (
                verify::completion_stage::RuleOutcome::Candidate(cand),
                false,
            ),
            verify::CompletionOutcome::Infeasible => {
                (verify::completion_stage::RuleOutcome::None, false)
            }
            verify::CompletionOutcome::Undecided => {
                (verify::completion_stage::RuleOutcome::None, true)
            }
        },
    )
}

pub(super) fn record_skeleton_outcome(
    km: &model::Model,
    vals: Vec<i64>,
    target: verify::completion_stage::CompletionTarget,
    (out, undecided): (verify::completion_stage::RuleOutcome, bool),
    memo: &mut guard::RunMemo,
    pending_skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) -> Option<heur::PrimalCandidate> {
    match out {
        verify::completion_stage::RuleOutcome::Candidate(cand) => Some(cand),
        verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
            for skel in list {
                verify::completion_stage::skeleton::push_unique_skeleton(
                    pending_skeletons,
                    skel,
                    clock,
                );
            }
            None
        }
        verify::completion_stage::RuleOutcome::None if undecided => {
            let skel_hash = verify::check::hash_int_columns(km, &vals);
            memo.tried_int_hashes.remove(&skel_hash);
            memo.deferred_int_hashes.insert(skel_hash);
            verify::completion_stage::skeleton::push_unique_skeleton(
                pending_skeletons,
                verify::PendingSkeleton {
                    values: vals,
                    source: target.source,
                    rule: target.rule,
                    active_slot: target.active_slot,
                },
                clock,
            );
            None
        }
        verify::completion_stage::RuleOutcome::None => None,
    }
}
