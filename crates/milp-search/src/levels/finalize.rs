//! Final incumbent reassembly, tie-breaking passes, and anytime-status normalization.

use milp_core::{clock, exec, invariant, problem};
use milp_exact::number;
use milp_model::policy;

use super::loop_step;
use super::reassemble;
use crate as search;
use crate::{commit, holds, tie_passes};

pub(super) struct FinalizeContext<'a> {
    pub(super) problem: &'a problem::Problem,
    pub(super) level_defs: &'a [(problem::objective::LevelId, problem::objective::Level)],
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) final_status: search::SolveStatus,
    pub(super) first_unsettled_reason: Option<clock::StopReason>,
}

/// Fails when `incumbent` breaks an enforced hold, or when `status` denies the feasible point an
/// earlier level already found: either way an inter-level reduction cut off that level's optimum.
fn check_against_settled_levels(
    status: search::SolveStatus,
    incumbent: Option<&search::IncumbentRecord>,
    holds: &[(problem::objective::LevelId, number::Rational)],
    levels: &[search::LevelOutcome],
) -> Result<(), invariant::Error> {
    if status == search::SolveStatus::Infeasible
        && levels.iter().any(|lvl| lvl.best_incumbent.is_some())
    {
        return Err(invariant::Error::new(
            &"levels::finalize::infeasible_after_incumbent",
        ));
    }
    let Some(inc) = incumbent else {
        return Ok(());
    };
    let kept = holds.iter().all(|(level, limit)| {
        inc.rank_objectives
            .get(level.slot())
            .is_some_and(|value| value <= limit)
    });
    if !kept {
        return Err(invariant::Error::new(&"levels::finalize::broken_hold"));
    }
    Ok(())
}

pub(super) fn finalize_levels_outcome(
    fctx: FinalizeContext<'_>,
    blocks: &[super::ActiveBlock],
    fixed_parent_cols: &[Option<i64>],
    hold_table: &holds::HoldTable,
    level_outcomes: Vec<search::LevelOutcome>,
    mut acc: loop_step::LevelAccumulators,
) -> Result<search::SolveOutcome, search::SearchError> {
    let num_levels = fctx.level_defs.len();
    let global_lex_pol = &fctx.mip_policy.search.lex_hold;
    let mut final_status = fctx.final_status;

    let mut assembled_incumbent = reassemble::reassemble_parent_incumbent(
        fctx.problem,
        blocks,
        fixed_parent_cols,
        global_lex_pol.fail_closed_cancel_reassembly.is_on(),
        level_outcomes
            .last()
            .map(|l: &search::LevelOutcome| l.incumbent_trail)
            .unwrap_or_default(),
    );

    if final_status == search::SolveStatus::Optimal
        && let Some(unsettled_reason) = fctx.first_unsettled_reason
    {
        final_status = if assembled_incumbent.is_some() {
            search::SolveStatus::FeasibleStopped {
                reason: unsettled_reason,
            }
        } else {
            search::SolveStatus::UnsettledStopped {
                reason: unsettled_reason,
            }
        };
        acc.final_opt = None;
    }

    if final_status == search::SolveStatus::Optimal
        && let Some(inc) = assembled_incumbent.take()
    {
        let last_lvl_id = fctx
            .level_defs
            .last()
            .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| *id);
        let exact_all = hold_table.exact_holds_for_component(0, num_levels);
        let tie_fixings = reassemble::collect_parent_tie_fixings(
            blocks,
            fixed_parent_cols,
            last_lvl_id,
            !hold_table.has_dropped(),
        );
        let (tied_inc, tie_stop) =
            tie_passes::resolve_optimal_face_ties(tie_passes::TiePassRequest {
                base_problem: fctx.problem,
                exact_holds: &exact_all,
                face_fixings: &tie_fixings,
                current_incumbent: inc,
                mip_policy: fctx.mip_policy,
                execution: fctx.execution,
                cancel: fctx.cancel,
                cumulative_sub_ticks: &mut acc.cumulative_sub_ticks,
                cumulative_stats: &mut acc.cumulative_stats,
                metrics_acc: &mut acc.total_metrics,
                heur_acc: &mut acc.total_heur,
            })?;
        assembled_incumbent = Some(tied_inc);
        if let Some(reason) = tie_stop {
            final_status = search::SolveStatus::FeasibleStopped { reason };
            acc.final_opt = None;
        } else if acc.final_opt.is_none() || !fctx.problem.tie().entries().is_empty() {
            acc.final_opt = assembled_incumbent
                .as_ref()
                .and_then(|rec| commit::verify::build_opt_witness(fctx.problem, rec, last_lvl_id));
        }
    }

    check_against_settled_levels(
        final_status,
        assembled_incumbent.as_ref(),
        &hold_table.exact_holds_for_component(0, num_levels),
        &level_outcomes,
    )?;

    // Strict anytime contract: NEVER report Optimal or FeasibleStopped without a verified incumbent.
    final_status = match final_status {
        search::SolveStatus::FeasibleStopped { reason } if assembled_incumbent.is_none() => {
            search::SolveStatus::UnsettledStopped { reason }
        }
        search::SolveStatus::Optimal if assembled_incumbent.is_none() => {
            acc.final_opt = None;
            search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::Fault,
            }
        }
        other => other,
    };

    Ok(search::SolveOutcome {
        status: final_status,
        incumbent: assembled_incumbent,
        levels: level_outcomes,
        metrics: acc.total_metrics,
        closes: acc.total_closes,
        heuristics: acc.total_heur,
        witnesses: search::SolveWitnesses {
            optimality: acc.final_opt,
            infeasibility_ray: acc.final_ray,
            vipr_status: acc.final_vipr_status,
            #[cfg(feature = "vipr")]
            vipr_proof: acc.final_vipr_proof,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: acc.level_vipr_proofs,
        },
    })
}

#[cfg(test)]
mod tests {
    use milp_core::problem::objective;
    use milp_core::space;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;

    use crate as search;

    fn incumbent(rank: &[i64]) -> search::IncumbentRecord {
        search::IncumbentRecord::new(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::zero(),
                source: heur::CandidateSource::PreLpTrivial,
                rule: None,
            },
            0,
            0,
            rank.iter().map(|&v| number::Rational::from(v)).collect(),
            space::lazy::Source::Heuristic,
            search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
        )
    }

    #[test]
    fn a_broken_hold_fails_loudly() {
        let holds = [(objective::LevelId::new(0), number::Rational::from(-20_i64))];
        let check = |rank: &[i64]| {
            super::check_against_settled_levels(
                search::SolveStatus::Optimal,
                Some(&incumbent(rank)),
                &holds,
                &[],
            )
            .map_err(|err| err.at())
        };
        assert_eq!(check(&[-20, 2]), Ok(()));
        assert_eq!(check(&[0, 0]), Err("levels::finalize::broken_hold"));
        assert_eq!(check(&[]), Err("levels::finalize::broken_hold"));
    }

    #[test]
    fn infeasible_after_an_incumbent_fails_loudly() {
        let level = |best_incumbent| search::LevelOutcome {
            level: objective::LevelId::new(0),
            status: search::SolveStatus::Optimal,
            best_dual_bound: None,
            best_incumbent,
            hold_state: search::HoldState::None,
            nodes_explored: 0,
            work_spent_sub_ticks: 0,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        let check = |found| {
            super::check_against_settled_levels(
                search::SolveStatus::Infeasible,
                None,
                &[],
                &[level(found)],
            )
            .map_err(|err| err.at())
        };
        assert_eq!(check(None), Ok(()));
        assert_eq!(
            check(Some(number::Rational::zero())),
            Err("levels::finalize::infeasible_after_incumbent")
        );
    }
}
