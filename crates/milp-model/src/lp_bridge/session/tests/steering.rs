//! Steering-only primal hints from paused barrier interiors and factored iterates.

use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain, exec};
use milp_simplex::{
    policy as simplex_policy, presolve as simplex_presolve, session as simplex_session,
};

use crate::lp_bridge::session;
use crate::policy;

fn banded_lp(seed: u64, fix_first: Option<i64>) -> problem::Problem {
    let cols = 120_usize;
    let mut b = builder::Builder::new();
    let vars: Vec<_> = (0..cols)
        .map(|i| {
            let col = match (i, fix_first) {
                (0, Some(val)) => column::Column::fixed(val, column::Integrality::Continuous),
                _ => column::Column::bounded(0, 10, column::Integrality::Continuous),
            };
            b.add_column(col.unwrap()).unwrap()
        })
        .collect();
    let mut state = seed;
    let mut next = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % bound
    };
    let planted: Vec<i64> = (0..cols)
        .map(|i| match (i, fix_first) {
            (0, Some(val)) => val,
            _ => 1 + next(8) as i64,
        })
        .collect();
    for row in 0..80_usize {
        let start = row * cols / 80;
        let mut terms = Vec::new();
        let mut rhs = 0_i64;
        for offset in 0..10_usize {
            let idx = (start + offset * 3) % cols;
            let coeff = 1 + (row + offset) as i64 % 5;
            terms.push((*vars.get(idx).unwrap(), coeff));
            rhs += coeff * *planted.get(idx).unwrap();
        }
        b.add_linear_domain(
            terms,
            domain::Range::Equal(rhs),
            constraint::Origin::Model(constraint::Tag::new(row as u32)),
        )
        .unwrap();
    }
    let costs: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 1 + (i * 7 % 23) as i64))
        .collect();
    b.add_level(
        objective::Sense::Minimize,
        costs,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    b.build().unwrap()
}

fn eager_race_policy() -> simplex_policy::RacePolicy {
    simplex_policy::RacePolicy::Auto(simplex_policy::RaceBudget {
        solo_work: 2_000,
        solo_passes: 0,
        analysis_share: 1.0,
        steps: 1,
        epochs: 32,
        early: None,
    })
}

fn eager_race_session(prob: &problem::Problem) -> session::LpSession {
    let mut lp = session::LpSession::from_problem(prob, policy::LpBridgePolicy::default()).unwrap();
    let model = Arc::new(lp.simplex.model().clone());
    let settings = simplex_policy::SimplexPolicy {
        race: eager_race_policy(),
        ..lp.simplex.policy()
    };
    lp.simplex = simplex_session::Session::new(model, settings);
    lp.set_execution(exec::Execution::Inline);
    lp
}

fn solve_for(
    lp: &mut session::LpSession,
    stop_sub: u64,
    cutoff: Option<i64>,
) -> session::LpOutcome {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_stop_frame_sub_ticks(stop_sub);
    let request = session::LpRequest {
        work: policy::DetBudget::from_sub_ticks(u64::MAX / 4),
        cutoff,
        ..session::LpRequest::from_policy(&policy::LpBridgePolicy::default())
    };
    lp.solve(request, None, frame.clock_mut()).unwrap()
}

#[test]
fn steering_primal_iterate_matches_primal_iterate_when_present() {
    let prob = banded_lp(0x5eed_1234, None);
    let mut lp =
        session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    assert_eq!(lp.steering_primal_iterate(), None);

    let outcome = solve_for(&mut lp, u64::MAX / 4, None);
    assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));
    assert_eq!(lp.simplex.best_interior_primal(), None);
    let exact = lp.primal_iterate().expect("optimal iterate");
    assert_eq!(
        lp.steering_primal_iterate().as_deref(),
        Some(exact.as_slice())
    );
}

#[test]
fn steering_primal_iterate_rejects_empty_and_non_finite_maps() {
    let prob = banded_lp(0x5eed_1234, None);
    let lp = session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    let c0 = *lp.lowered().col_map.first().unwrap();
    let c1 = *lp.lowered().col_map.get(1).unwrap();
    assert_eq!(session::map_finite_primals(&[], &[]), Some(Vec::new()));
    assert_eq!(session::map_finite_primals(&[], &[1.0, 2.0]), None);
    assert_eq!(session::map_finite_primals(&[c0, c1], &[]), None);
    assert_eq!(session::map_finite_primals(&[c0, c1], &[1.0]), None);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(session::map_finite_primals(&[c0, c1], &[bad, 2.0]), None);
        assert_eq!(session::map_finite_primals(&[c0, c1], &[1.0, bad]), None);
    }
    assert_eq!(
        session::map_finite_primals(&[c1, c0], &[1.5, 2.5]),
        Some(vec![2.5, 1.5])
    );
}

#[test]
fn steering_primal_iterate_prefers_paused_interior_point_without_certifying_anything() {
    let prob = banded_lp(0x5eed_1234, None);
    let mut whole_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut whole_lp = eager_race_session(&prob);
    let request = session::LpRequest {
        work: policy::DetBudget::from_sub_ticks(u64::MAX / 4),
        ..session::LpRequest::from_policy(&policy::LpBridgePolicy::default())
    };
    let whole_outcome = whole_lp.solve(request, None, &mut whole_clk).unwrap();
    assert!(matches!(whole_outcome, session::LpOutcome::Optimal { .. }));
    let total_sub = whole_clk.spent_sub_ticks();

    // Even when a budget-paused race leaves the simplex arm in the Stopped state (so
    // primal_iterate() is Some), steering_primal_iterate() prefers best_interior_primal().
    let mut saw_interior = false;
    for part in 1..40_u64 {
        let mut lp = eager_race_session(&prob);
        let outcome = solve_for(&mut lp, total_sub / 40 * part, None);
        if let Some(expected_interior) = lp.simplex.best_interior_primal().map(<[f64]>::to_vec) {
            saw_interior = true;
            assert!(!lp.simplex.is_optimal());
            assert!(lp.simplex.bound_certificate().unwrap().is_none());
            assert!(lp.simplex.cutoff_certificate().is_none());
            assert!(matches!(outcome, session::LpOutcome::Unsolved { .. }));

            let expected = session::map_finite_primals(&lp.lowered().col_map, &expected_interior)
                .expect("finite mapped interior point");
            let hint = lp
                .steering_primal_iterate()
                .expect("paused race with interior iterate must yield steering hint");
            assert_eq!(hint, expected);
            assert_eq!(hint.len(), lp.lowered().col_map.len());
            assert!(hint.iter().all(|v| v.is_finite()));

            let col0 = prob.columns().iter().next().unwrap().0;
            let _ = lp.tighten_column(col0, domain::Side::Upper, 9).unwrap();
            assert_eq!(lp.simplex.best_interior_primal(), None);
            assert_eq!(lp.steering_primal_iterate(), None);
            break;
        }
    }
    assert!(
        saw_interior,
        "expected at least one paused race with interior point"
    );
}

#[test]
fn steering_primal_iterate_uncrushes_pending_presolve_warm_interior_point() {
    let prob = banded_lp(0x5eed_5678, Some(2));
    let mut lp =
        session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    let red_policy = simplex_policy::SimplexPolicy {
        race: eager_race_policy(),
        ..lp.policy().to_simplex_policy()
    };
    let orig_model = lp.lowered().simplex_model.as_ref();
    let presolve_once = || match simplex_presolve::presolve(orig_model) {
        simplex_presolve::Outcome::Presolved(p) => *p,
        _ => panic!("expected presolved reduced LP"),
    };
    let mut probe =
        milp_lp::presolve::ReducedLp::new(presolve_once(), red_policy, exec::Execution::Inline);
    let mut whole_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = milp_simplex::solve::Request::new(milp_simplex::solve::Budget::new(
        milp_simplex::solve::Pivots::new(u32::MAX / 4),
    ));
    assert!(matches!(
        probe.session.solve_with_clock(req, None, &mut whole_clk),
        Ok(milp_simplex::solve::Outcome::Optimal(_))
    ));
    let total_sub = whole_clk.spent_sub_ticks();

    let mut paused = None;
    for part in 1..40_u64 {
        let mut candidate =
            milp_lp::presolve::ReducedLp::new(presolve_once(), red_policy, exec::Execution::Inline);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_stop_frame_sub_ticks(total_sub / 40 * part);
        let _ = candidate
            .session
            .solve_with_clock(req, None, frame.clock_mut());
        if candidate.session.best_interior_primal().is_some() {
            paused = Some(candidate);
            break;
        }
    }
    let paused = paused.expect("expected paused presolved race with interior point");
    let uncrushed_interior = paused
        .uncrush_interior_primal()
        .expect("paused presolved race must uncrush interior point");
    assert_eq!(uncrushed_interior.len(), prob.columns().len());
    assert!(uncrushed_interior.iter().all(|v| v.is_finite()));
    assert!((uncrushed_interior.first().copied().unwrap() - 2.0).abs() < 1e-12);
    assert!(!paused.session.is_optimal());
    assert!(paused.session.bound_certificate().unwrap().is_none());

    lp.basis.presolve_warm_state =
        session::PresolveWarmState::Pending(Box::new(session::PendingPresolveWarm {
            reduced: paused,
            active_obj_slot: 0,
        }));

    let hint = lp
        .steering_primal_iterate()
        .expect("pending presolved race must yield uncrushed steering hint");
    assert_eq!(hint, uncrushed_interior);
    assert!(!lp.simplex.is_optimal());
    assert!(lp.simplex.bound_certificate().unwrap().is_none());

    lp.discard_pending_presolve_warm();
    assert_eq!(lp.steering_primal_iterate(), None);
}
