use milp_core::{clock, exec, invariant};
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

// A fault inside a sub-MIP is no "no solution found": it leaves the heuristic with its cause.
#[test]
fn fatal_search_error_passes_on_worker_and_model_faults() {
    let panicked = exec::ExecError::WorkerPanicked {
        solve: exec::SolveId::new(0),
        worker: clock::WorkerId::MAIN,
    };
    for fault in [
        search::SearchError::from(panicked),
        search::SearchError::from(exec::ExecError::PoolShutDown),
        search::SearchError::Model {
            detail: "model failure".to_owned(),
        },
    ] {
        let cause = fault.to_string();
        let passed = super::SearchSubSolveRunner::fatal_search_error(fault).expect("a fault");
        assert!(matches!(passed, heur::HeurError::SubSolve(_)), "{passed}");
        assert_eq!(search::SearchError::from(passed).to_string(), cause);
    }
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

#[test]
fn solve_submip_keeps_its_incumbent_under_every_larger_overshot_budget() {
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
        (out.candidate.is_some(), clk.spent_sub_ticks())
    };

    let (_, full_spent) = run(policy::HeurPolicy::default()
        .submip
        .submip_work_cap
        .sub_ticks());
    let runs: Vec<(u64, bool)> = (1..=128_u64)
        .map(|k| full_spent / 128 * k)
        .map(|cap| (cap, run(cap).0))
        .collect();
    let dropped: Vec<u64> = runs
        .iter()
        .skip_while(|&&(_, found)| !found)
        .filter(|&&(_, found)| !found)
        .map(|&(cap, _)| cap)
        .collect();
    assert!(runs.iter().any(|&(_, found)| found));
    assert!(
        dropped.is_empty(),
        "larger budgets dropped an incumbent a smaller one kept: {dropped:?}"
    );
}

#[test]
fn certify_found_point_spends_no_lp_work_on_an_expired_frame() {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_exact::number;
    use milp_heur::submip;
    use milp_model::kernel::model;

    // min 2x + 2y st 2x + 2y >= 3, x binary, y in [0, 2]; `mixed` decides whether y is continuous.
    let build = |mixed: bool| {
        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = if mixed {
            b.add_continuous(0_i64, 2_i64).expect("y")
        } else {
            b.add_integer(0_i64, 2_i64).expect("y")
        };
        b.add_linear_domain(
            vec![(x, 2), (y, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            objective::Sense::Minimize,
            vec![(x, 2), (y, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        model::Model::from_problem(&b.build().expect("problem")).expect("kernel model")
    };
    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let certify = |mixed: bool, y: number::Rational, cancel: Option<&clock::CancelToken>| {
        let km = build(mixed);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut build_frame = clk.push_frame_sub_ticks(u64::MAX);
        let proj = submip::ProjectedSubModel::build(&km, &spec, &[], &mut build_frame)
            .expect("projection builds")
            .expect("projection is feasible");
        let _ = build_frame.finish();
        let mut frame = clk.push_frame_sub_ticks(1);
        frame.charge_sub_ticks(1);
        let before = frame.elapsed_sub_ticks();
        let cand = super::certify_found_point(
            &proj,
            &submip::SubSolveRequest {
                km: &km,
                spec: &spec,
                extras: submip::SubMipExtraInput::default(),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
            },
            &[number::Rational::one(), y],
            cancel,
            &mut frame,
        )
        .expect("certification succeeds");
        let charged = frame.finish() > before;
        assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);
        assert_eq!(clk.family_count(clock::CounterFamily::Factorisation), 0);
        (cand.is_some(), charged)
    };
    let half = number::Rational::new(1_i128, 2_i128).expect("1/2");

    assert_eq!(certify(false, number::Rational::one(), None), (true, true));
    assert_eq!(certify(true, half, None), (true, true));
    // Infeasible points never pass, with or without the frame.
    assert!(!certify(false, number::Rational::zero(), None).0);
    assert!(!certify(true, number::Rational::zero(), None).0);

    let token = clock::CancelToken::new();
    token.cancel();
    assert_eq!(
        certify(false, number::Rational::one(), Some(&token)),
        (false, false)
    );
}

#[test]
fn with_ablation_forwards_parent_overrides_into_submip() {
    use milp_heur::submip;
    use milp_model::ablation;

    let km = build_sub_solve_knapsack(24);
    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let run = |runner: &dyn submip::SubSolveRunner| {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = runner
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
        (
            clk.spent_sub_ticks(),
            out.lp_solves,
            out.reach,
            out.candidate.map(|c| c.values),
        )
    };

    let empty = ablation::AblationOverrides::default();
    let base = run(&super::SUB_SOLVER);
    let wrapped_empty = run(&super::SUB_SOLVER.with_ablation(&empty));
    assert_eq!(
        wrapped_empty, base,
        "empty AblationOverrides must be bit-identical to default SUB_SOLVER"
    );

    let mut no_cuts = ablation::AblationOverrides::default();
    for fam in ablation::CutFamily::ALL {
        no_cuts.disable(ablation::ComponentId::Cut(fam));
    }
    let ablated = run(&super::SUB_SOLVER.with_ablation(&no_cuts));
    assert_ne!(
        (ablated.0, ablated.1),
        (base.0, base.1),
        "disabling all cut families via with_ablation must change sub-MIP execution"
    );
}

#[test]
fn nested_submip_disables_recursive_heuristics() {
    use milp_heur::submip::{self, SubSolveRunner as _};

    let spec = submip::SubMipSpec::from_fixed(
        Vec::new(),
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let sub_pol = super::SearchSubSolveRunner::build_sub_policy(
        &spec,
        &submip::SubMipExtraInput::default(),
        &heur_pol,
        &lp_pol,
        super::SubMipCaps {
            budget_sub_ticks: 100_000,
            stop_sub_ticks: 100_000,
        },
        super::StopPolicy::Full,
    );
    // Nested sub-MIPs disable recursive sub-MIP heuristics and enforce `submip_depth == 0`.
    assert!(sub_pol.heur.submip.enabled.is_off());

    let km = build_sub_solve_knapsack(8);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = super::SearchSubSolveRunner::at_depth(1)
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
        .expect("depth-guarded sub-solve returns cleanly");
    assert_eq!(out.reach, submip::SubMipReach::NotRun);
    assert_eq!(clk.spent_sub_ticks(), 0);
}
