use milp_core::{clock, invariant};
use milp_heur as heur;
use milp_model::policy;
use milp_presolve::record as presolve_record;

use crate as search;
use crate::branch;

#[test]
fn fatal_search_error_isolates_invariants_and_invalid_policy() {
    let inv = invariant::Error::new(&"broken invariant");
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Invariant {
            detail: inv
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Presolve {
            error: presolve_record::PresolveError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));

    let pol_err = policy::PolicyError::PerMilleOutOfRange { value: 1_001 };
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::InvalidPolicy {
            error: pol_err,
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::InvalidPolicy(pol_err),
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::InvalidPolicy(pol_err),
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
}

#[test]
fn fatal_search_error_skips_recoverable_sub_solve_errors() {
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Lp {
            detail: "lp failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Model {
            detail: "model failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Verify {
            detail: "verify failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Presolve {
            error: presolve_record::PresolveError::ArithmeticOverflow,
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::Stopped {
                reason: clock::StopReason::WorkLimit,
            },
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::Stopped {
                reason: clock::StopReason::Fault,
            },
        })
        .is_none()
    );
}

fn build_sub_solve_knapsack(n: usize) -> milp_model::kernel::model::Model {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::model;

    let mut b = builder::Builder::new();
    let mut cap_terms = Vec::with_capacity(n);
    let mut obj_terms = Vec::with_capacity(n);
    for i in 0..n {
        let col = b.add_binary().expect("binary col");
        let w = 11_i64 + i64::try_from((i * 7) % 19).expect("small");
        let v = 13_i64 + i64::try_from((i * 11) % 23).expect("small");
        cap_terms.push((col, w));
        obj_terms.push((col, -v));
    }
    let cap = cap_terms
        .iter()
        .map(|&(_, w)| w)
        .sum::<i64>()
        .saturating_div(2);
    b.add_linear_domain(
        cap_terms,
        domain::Range::AtMost(cap),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("cap row");
    b.add_level(
        objective::Sense::Minimize,
        obj_terms,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("problem");
    model::Model::from_problem(&prob).expect("kernel model")
}

#[test]
fn solve_submip_respects_outer_stop_frame_and_expires_caller_frame() {
    use milp_heur::submip::{self, SubSolveRunner as _};

    let km = build_sub_solve_knapsack(24);
    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let cap = heur_pol.submip.submip_work_cap.sub_ticks();

    // Measure unstopped spend first so `tight_stop` is guaranteed strictly smaller than full work.
    let mut full_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let full_out = super::SUB_SOLVER
        .solve_submip(
            submip::SubSolveRequest {
                km: &km,
                spec: &spec,
                extras: submip::SubMipExtraInput::default(),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
            },
            None,
            &mut full_clk,
        )
        .expect("unstopped sub-solve succeeds");
    let full_spent = full_clk.spent_sub_ticks();
    assert!(
        full_spent > 1_000,
        "expected non-trivial unstopped work on 24-var knapsack, got {full_spent} (reach={:?})",
        full_out.reach
    );
    let tight_stop = (full_spent / 3).max(1);
    assert!(tight_stop < full_spent && tight_stop < cap);

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut stop = clk.push_stop_frame_sub_ticks(tight_stop);
    let outcome = super::SUB_SOLVER
        .solve_submip(
            submip::SubSolveRequest {
                km: &km,
                spec: &spec,
                extras: submip::SubMipExtraInput::default(),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
            },
            None,
            stop.clock_mut(),
        )
        .expect("sub-solve succeeds");
    let is_expired = stop.is_expired();
    let spent = stop.finish();
    assert!(
        is_expired,
        "outer stop frame must be marked expired when sub-MIP hits tight_stop={tight_stop} (spent={spent}, full_spent={full_spent}, reach={:?})",
        outcome.reach
    );
    assert!(
        outcome.candidate.is_none(),
        "truncated sub-MIP must not run post-stop candidate verification"
    );
    assert!(
        spent >= tight_stop,
        "spent {spent} should meet expired tight_stop {tight_stop}"
    );
    assert!(
        spent < full_spent,
        "spent {spent} leaked to or past full_spent {full_spent} (tight_stop={tight_stop}, cap={cap})"
    );
}

#[test]
fn solve_submip_is_prefix_deterministic_across_larger_outer_stops() {
    use milp_heur::submip::{self, SubSolveRunner as _};

    let km = build_sub_solve_knapsack(6);
    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let stop_a = clock::DetClock::SUB_TICKS_PER_TICK.saturating_mul(512);
    let stop_b = stop_a.saturating_mul(2);

    let run = |outer_stop: u64| {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut stop = clk.push_stop_frame_sub_ticks(outer_stop);
        let out = super::SUB_SOLVER
            .solve_submip(
                submip::SubSolveRequest {
                    km: &km,
                    spec: &spec,
                    extras: submip::SubMipExtraInput::default(),
                    heur_policy: &heur_pol,
                    lp_policy: &lp_pol,
                },
                None,
                stop.clock_mut(),
            )
            .expect("sub-solve succeeds");
        assert!(!stop.is_expired());
        let spent = stop.finish();
        (out, spent)
    };

    let (out_a, spent_a) = run(stop_a);
    let (out_b, spent_b) = run(stop_b);
    assert_eq!(spent_a, spent_b);
    assert_eq!(out_a.lp_solves, out_b.lp_solves);
    assert_eq!(out_a.presolve_infeasible, out_b.presolve_infeasible);
    assert_eq!(out_a.reach, out_b.reach);
    assert_eq!(
        out_a.candidate.as_ref().map(|c| &c.values),
        out_b.candidate.as_ref().map(|c| &c.values)
    );
}

#[test]
fn solve_submip_returns_incumbents_found_before_its_own_budget_ran_out() {
    use milp_heur::submip::{self, SubSolveRunner as _};

    let km = build_sub_solve_knapsack(24);
    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let lp_pol = policy::LpBridgePolicy::default();
    let run = |cap_sub_ticks: u64| {
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.submip_work_cap = policy::DetBudget::from_sub_ticks(cap_sub_ticks);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = super::SUB_SOLVER
            .solve_submip(
                submip::SubSolveRequest {
                    km: &km,
                    spec: &spec,
                    extras: submip::SubMipExtraInput::default(),
                    heur_policy: &heur_pol,
                    lp_policy: &lp_pol,
                },
                None,
                &mut clk,
            )
            .expect("sub-solve succeeds");
        (out, clk.spent_sub_ticks())
    };

    let (full, full_spent) = run(policy::HeurPolicy::default()
        .submip
        .submip_work_cap
        .sub_ticks());
    assert!(full.candidate.is_some());
    let truncated_hits = (1..16_u64)
        .filter(|k| run(full_spent / 16 * k).0.candidate.is_some())
        .count();
    assert!(
        truncated_hits > 0,
        "every incumbent of a budget-truncated sub-MIP was dropped (full_spent={full_spent})"
    );
}
