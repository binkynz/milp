//! Unified deterministic primal heuristics subsystem for `milp-mip`.
//!
//! Coordinates LP-free constructive/local-search passes ([`lp_free`]), 5-strategy LP-guided
//! diving, root sprint, and two-stage projection feasibility pump ([`diving`]), chunked
//! single-worker inline LNS sub-MIP neighborhoods ([`submip`]), and a single [`clock::ClockFrame`]-metered
//! adaptive portfolio manager ([`manager`]).
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod diving;
pub mod lp_free;
pub mod manager;
pub mod submip;

use milp_core::clock;

use crate::candidate;
use crate::search::state;

/// Evaluates a heuristic [`candidate::CandidatePoint`] through [`candidate::CandidateEvaluator`]
/// against `ctx` and offers any verified improvement to `shared`.
pub fn submit_candidate(
    ctx: &state::LevelContext,
    shared: &mut state::SharedState,
    cand: candidate::CandidatePoint,
    worker_clock: &mut clock::WorkClock,
) -> Option<state::IncumbentState> {
    let mut eval_ctx =
        candidate::EvaluationContext::new(&ctx.original_problem, &ctx.postsolve, ctx.active_level)
            .with_held(&ctx.held_limits);
    if let (Some(rm), Some(rs)) = (&ctx.raw_model, &ctx.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }

    let evaluator = candidate::CandidateEvaluator::new();
    match evaluator.evaluate(&eval_ctx, cand, worker_clock) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            let inc = state::IncumbentState::from_accepted(&ctx.original_problem, acc);
            if shared.offer_incumbent(inc.clone()) {
                Some(inc)
            } else {
                None
            }
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::point;
    use milp_exact::number;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::search::state;
    use crate::{candidate, config, heur};

    #[test]
    fn submit_candidate_verifies_and_updates_shared_incumbent() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 5)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let ctx = state::LevelContext::new(
            Arc::clone(&problem),
            Arc::clone(&problem),
            Arc::new(postsolve::Postsolve::identity()),
            &structure::Structure::new(),
            level::Id::new(0),
            Vec::new(),
        );
        let cfg = config::EngineConfig::default();
        let mut shared = state::SharedState::new(2, &cfg);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let first = heur::submit_candidate(
            &ctx,
            &mut shared,
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![0, 1])),
            &mut clk,
        );
        assert!(first.is_some());
        assert_eq!(
            shared.incumbent_objective(),
            Some(&number::Rational::from(5))
        );

        let second = heur::submit_candidate(
            &ctx,
            &mut shared,
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![1, 0])),
            &mut clk,
        );
        assert!(second.is_some());
        assert_eq!(
            shared.incumbent_objective(),
            Some(&number::Rational::from(2))
        );
    }
}
