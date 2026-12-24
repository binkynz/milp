#![allow(clippy::expect_used)]

//! Integration tests for [`milp_search::SearchSubSolveRunner`].

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_heur::{self as heur, submip};
use milp_model::kernel::model;
use milp_model::policy;

fn build_knapsack_km() -> (model::Model, Vec<problem::column::Id>) {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(2),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 5), (x1, 2), (x2, 3)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    (km, vec![x0, x1, x2])
}

#[test]
fn recursion_guard_short_circuits_nonzero_submip_depth() {
    let (km, cols) = build_knapsack_km();
    let runner = milp_search::SearchSubSolveRunner::at_depth(1);
    assert_eq!(runner.submip_depth(), 1);
    let spec = submip::SubMipSpec::from_fixed(
        vec![(*cols.first().expect("c0"), 0)],
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::LocalBranching),
    );
    let extras = submip::SubMipExtraInput {
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let out =
        submip::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
            .expect("guarded run");
    assert!(out.candidate.is_none());
    assert_eq!(out.lp_solves, 0);
    assert!(!out.presolve_infeasible);
    assert_eq!(out.reach, submip::SubMipReach::NotRun);
}

#[test]
fn sequential_runner_solves_override_objective_feasibility_first_in_presolve() {
    let (km, cols) = build_knapsack_km();
    let runner = milp_search::SearchSubSolveRunner::new();
    assert_eq!(runner.submip_depth(), 0);

    // Fix x0 = 0, minimize override objective (favoring x1 + x2 with original obj cutoff < 6).
    let mut spec = submip::SubMipSpec::from_fixed(
        vec![(*cols.first().expect("c0"), 0)],
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::Proximity),
    );
    spec.override_objective = Some(vec![
        (*cols.get(1).expect("c1"), -1),
        (*cols.get(2).expect("c2"), 1),
    ]);
    spec.cutoff_objective_upper = Some(number::Rational::from(6_i64));
    spec.stop_mode = submip::SubMipStopMode::StopOnFirst;

    let extras = submip::SubMipExtraInput {
        search_mode: submip::SubMipSearchMode::FeasibilityFirst,
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let out =
        submip::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
            .expect("sub-solve ok");
    let cand = out.candidate.expect("candidate");
    assert_eq!(
        cand.values,
        vec![
            number::Rational::zero(),
            number::Rational::from(1_i64),
            number::Rational::from(1_i64),
        ]
    );
    // Presolve fixes every column, so there is no sub-root LP to report on.
    assert_eq!(out.lp_solves, 0);
    assert_eq!(out.reach, submip::SubMipReach::NotRun);
    assert!(!out.presolve_infeasible);
}

#[test]
fn sequential_runner_solves_override_objective_past_the_root_and_reports_reach() {
    // Vertex cover of a circulant graph: too cyclic for presolve to finish.
    const N: usize = 21;
    let mut b = problem::builder::Builder::new();
    let cols = (0..N)
        .map(|_| b.add_binary().expect("x"))
        .collect::<Vec<_>>();
    let edges = [1, 4, 6]
        .into_iter()
        .flat_map(|step| (0..N).map(move |i| (i, (i + step) % N)))
        .collect::<Vec<_>>();
    for &(u, v) in &edges {
        b.add_linear_domain(
            vec![(*cols.get(u).expect("u"), 1), (*cols.get(v).expect("v"), 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("edge");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        cols.iter().map(|&c| (c, 1_i64)).collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");

    let cutoff = number::Rational::from(18_i64);
    let mut spec = submip::SubMipSpec::from_fixed(
        vec![(*cols.first().expect("c0"), 0)],
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::Proximity),
    );
    spec.override_objective = Some(cols.iter().copied().zip((1_i64..=5).cycle()).collect());
    spec.cutoff_objective_upper = Some(cutoff.clone());
    spec.stop_mode = submip::SubMipStopMode::StopOnFirst;

    let runner = milp_search::SearchSubSolveRunner::new();
    let extras = submip::SubMipExtraInput {
        search_mode: submip::SubMipSearchMode::FeasibilityFirst,
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out =
        submip::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
            .expect("sub-solve ok");

    let cand = out.candidate.expect("candidate");
    let one = number::Rational::from(1_i64);
    assert_eq!(cand.values.first(), Some(&number::Rational::zero()));
    assert!(cand.objective <= cutoff);
    for (u, v) in edges {
        assert!(cand.values.get(u) == Some(&one) || cand.values.get(v) == Some(&one));
    }
    assert!(out.lp_solves > 0);
    assert!(matches!(
        out.reach,
        submip::SubMipReach::RootSolved {
            to_first_leaf_sub_ticks: Some(_),
            ..
        }
    ));
}

#[test]
fn sequential_runner_reports_presolve_infeasible_on_contradictory_fixings() {
    let (km, cols) = build_knapsack_km();
    let runner = milp_search::SearchSubSolveRunner::new();
    let spec = submip::SubMipSpec::from_fixed(
        vec![
            (*cols.first().expect("c0"), 0),
            (*cols.get(1).expect("c1"), 0),
            (*cols.get(2).expect("c2"), 0),
        ],
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::LocalBranching),
    );
    let extras = submip::SubMipExtraInput {
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let out =
        submip::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
            .expect("infeasible sub-solve ok");
    assert!(out.candidate.is_none());
    assert!(out.presolve_infeasible);
}

#[test]
fn sequential_runner_isolates_from_parent_vipr_policy() {
    let (km, cols) = build_knapsack_km();
    let runner = milp_search::SearchSubSolveRunner::new();
    let mut parent_mip = policy::MipPolicy::default();
    parent_mip.cert.mode = policy::CertifiedMode::Vipr;
    assert_eq!(parent_mip.cert.mode, policy::CertifiedMode::Vipr);

    let spec = submip::SubMipSpec::from_fixed(
        vec![(*cols.first().expect("c0"), 1)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    let extras = submip::SubMipExtraInput {
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = submip::run_submip_with_extras(
        &km,
        &spec,
        extras,
        &parent_mip.heur,
        &parent_mip.lp_bridge,
        None,
        &mut clk,
    )
    .expect("sub-solve with parent vipr policy");
    assert!(out.candidate.is_some());
    assert_eq!(parent_mip.cert.mode, policy::CertifiedMode::Vipr);
}

#[test]
fn sequential_runner_charges_sub_ticks_without_node_overweight_from_a_parent_basis() {
    use milp_model::lp_bridge::{basis, session};

    let (km, cols) = build_knapsack_km();
    let runner = milp_search::SearchSubSolveRunner::new();
    let spec = submip::SubMipSpec::from_fixed(
        vec![(*cols.first().expect("c0"), 0)],
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::LocalBranching),
    );
    let lp_pol = policy::LpBridgePolicy::default();
    let heur_pol = policy::HeurPolicy::default();
    let mut setup_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut lp = session::LpSession::from_kernel_model(&km, lp_pol).expect("lp");
    let _ = lp
        .solve(
            session::LpRequest::from_policy(&lp_pol),
            None,
            &mut setup_clk,
        )
        .expect("lp solve");
    let parent_basis = lp.capture_basis(basis::CaptureWeights::Omit);
    let hint = submip::WarmBasisHint {
        basis: &parent_basis,
        parent_lowered: Some(lp.lowered()),
    };

    let extras = submip::SubMipExtraInput {
        warm_basis: Some(hint),
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out =
        submip::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
            .expect("sub-solve with parent basis");
    assert!(out.candidate.is_some());
    // Must not feed already-weighted sub-ticks into `CounterFamily::Node` (85x overcharge).
    assert_eq!(clk.family_count(clock::CounterFamily::Node), 0);
    assert!(clk.spent_sub_ticks() > 0);
    assert!(clk.spent_sub_ticks() < heur_pol.submip.submip_work_cap.sub_ticks());
}
