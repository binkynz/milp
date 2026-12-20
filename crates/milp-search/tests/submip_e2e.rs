#![allow(clippy::expect_used)]

//! End-to-end auxiliary sub-MIP tests executed through [`SearchSubSolveRunner`].

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_heur::heur::{self, submip};
use milp_model::kernel::model;
use milp_model::policy;
use milp_search::search::SearchSubSolveRunner;

fn make_spec(
    fixed_integers: Vec<(problem::column::Id, i64)>,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
) -> submip::SubMipSpec {
    submip::SubMipSpec::from_fixed(fixed_integers, source, rule)
}

fn run_e2e(
    km: &model::Model,
    spec: &submip::SubMipSpec,
    search_mode: submip::SubMipSearchMode,
    heur_pol: &policy::HeurPolicy,
    lp_pol: &policy::LpBridgePolicy,
    clk: &mut clock::DetClock,
) -> submip::SubMipOutcome {
    let runner = SearchSubSolveRunner::new();
    let extras = submip::SubMipExtraInput {
        search_mode,
        sub_solver: Some(&runner),
        ..submip::SubMipExtraInput::default()
    };
    submip::run_submip_with_extras(km, spec, extras, heur_pol, lp_pol, None, clk).expect("ok")
}

#[test]
fn submip_solves_projected_binary_problem_with_cutoff() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 9_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let mut spec = make_spec(
        vec![(x0, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    spec.cutoff_objective_upper = Some(number::Rational::from(5_i64));
    let out = run_e2e(
        &km,
        &spec,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    let cand = out.candidate.expect("candidate");
    assert!(cand.objective <= number::Rational::from(5_i64));
}

#[test]
fn submip_finds_odd_cycle_optimum_across_depth_ladder() {
    for d in [8_usize, 15, 16, 17, 32, 64] {
        let n = 2 * d + 1;
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
        for (i, &u) in cols.iter().enumerate() {
            let Some(&v) = cols.get((i + 1) % n) else {
                continue;
            };
            b.add_linear(
                [(u, 1_i64), (v, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cover");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let spec = make_spec(
            Vec::new(),
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
        );
        let run = || {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let out = run_e2e(
                &km,
                &spec,
                submip::SubMipSearchMode::Optimality,
                &policy::HeurPolicy::default(),
                &policy::LpBridgePolicy::default(),
                &mut clk,
            );
            (
                out.candidate.map(|c| c.objective),
                out.reach,
                clk.spent_sub_ticks(),
            )
        };
        let first = run();
        assert_eq!(
            first.0,
            Some(number::Rational::from(i64::try_from(d + 1).unwrap_or(0)))
        );
        assert!(matches!(
            first.1,
            submip::SubMipReach::RootSolved {
                to_first_leaf_sub_ticks: Some(_),
                ..
            }
        ));
        assert_eq!(first, run(), "D = {d}");
    }
}

#[test]
fn submip_returns_none_when_fixed_and_tightened_bounds_leave_row_infeasible() {
    let mut b = problem::builder::Builder::new();
    let x0 = b
        .add_column(
            problem::column::Column::bounded(0_i64, 10_i64, problem::column::Integrality::Integer)
                .expect("x0 col"),
        )
        .expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_binary().expect("z");

    b.add_linear(
        [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("eq0");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64), (z, 10_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let mut spec = make_spec(
        vec![(z, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    spec.tightened_bounds = vec![(x0, domain::Side::Lower, 9)];

    let out = run_e2e(
        &km,
        &spec,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    assert!(out.candidate.is_none());
    assert!(out.presolve_infeasible);
}

#[test]
fn submip_recovers_when_root_lp_is_unsolved() {
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_binary().expect("y0");
    let y1 = b2.add_binary().expect("y1");
    let y2 = b2.add_binary().expect("y2");
    let y3 = b2.add_binary().expect("y3");
    b2.add_linear(
        [(y0, 1_i64), (y1, 1_i64), (y2, 1_i64), (y3, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b2.add_linear(
        [(y0, 2_i64), (y1, 3_i64), (y2, 1_i64), (y3, 1_i64)],
        problem::scalar::LinearRange::ge(3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("knap");
    b2.add_level(
        problem::objective::Sense::Minimize,
        [(y0, 4_i64), (y1, 5_i64), (y2, 1_i64), (y3, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let p2 = b2.build().expect("p2");
    let km2 = model::Model::from_problem(&p2).expect("km2");
    let mut lp_pol = policy::LpBridgePolicy::default();
    lp_pol.pivot_floor = policy::PositiveCount::const_new(1);
    lp_pol.max_node_pivots = policy::PositiveCount::const_new(1);
    let heur_pol = policy::HeurPolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut spec2 = make_spec(
        vec![(y0, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    spec2.cutoff_objective_upper = Some(number::Rational::from(8_i64));
    let out = run_e2e(
        &km2,
        &spec2,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    let cand = out
        .candidate
        .expect("root Unsolved must fall back to recovery/branching");
    assert!(cand.objective < number::Rational::from(8_i64));
}

#[test]
fn submip_cutoff_rejects_ties_on_single_last_level_and_allows_ties_on_multilevel() {
    let build_problem = |multi_level: bool| {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 2_i64), (x1, 5_i64), (x2, 5_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        if multi_level {
            b.add_level(
                problem::objective::Sense::Minimize,
                [(x0, 1_i64), (x1, 1_i64), (x2, 3_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("lvl1");
        }
        let prob = b.build().expect("prob");
        (model::Model::from_problem(&prob).expect("km"), x0)
    };

    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let (km_single, x0_single) = build_problem(false);
    let mut spec_single = make_spec(
        vec![(x0_single, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    spec_single.cutoff_objective_upper = Some(number::Rational::from(5_i64));
    let mut clk_single =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let out_single = run_e2e(
        &km_single,
        &spec_single,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk_single,
    );
    assert!(
        out_single.candidate.is_none(),
        "single-level Position::Last submip must reject equal-objective tie",
    );

    let (km_multi, x0_multi) = build_problem(true);
    let mut spec_multi = make_spec(
        vec![(x0_multi, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    spec_multi.cutoff_objective_upper = Some(number::Rational::from(5_i64));
    let mut clk_multi =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let out_multi = run_e2e(
        &km_multi,
        &spec_multi,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk_multi,
    );
    let res_multi = out_multi
        .candidate
        .expect("multi-level submip allows level-0 tie for lower levels");
    assert_eq!(res_multi.objective, number::Rational::from(5_i64));
}

#[test]
fn submip_uncrush_preserves_continuous_fraction_and_recovers_presolve_solved() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    b.add_linear(
        [(z, 2_i64), (x0, -2_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let spec = make_spec(
        vec![(x0, 1)],
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let out = run_e2e(
        &km,
        &spec,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    let cand = out
        .candidate
        .expect("presolve-solved fractional continuous subproblem must recover");
    let expected_z = number::Rational::new(3_i128, 2_i128).expect("rational");
    let expected_obj = number::Rational::new(5_i128, 2_i128).expect("rational");
    assert_eq!(cand.values.get(z.slot()), Some(&expected_z));
    assert_eq!(cand.objective, expected_obj);
}

#[test]
fn submip_respects_active_slot_and_stop_on_first_mode() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("lvl0");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 10_i64), (x1, 3_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("lvl1");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let mut spec_stop_first = make_spec(
        Vec::new(),
        heur::CandidateSource::LocalBranching,
        Some(heur::RuleFamily::Proximity),
    );
    spec_stop_first.cutoff_objective_upper = Some(number::Rational::from(5_i64));
    spec_stop_first.active_slot = 1;
    spec_stop_first.stop_mode = submip::SubMipStopMode::StopOnFirst;
    let out = run_e2e(
        &km,
        &spec_stop_first,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    let cand = out.candidate.expect("slot-1 candidate found");
    assert_eq!(
        cand.values.get(x0.slot()),
        Some(&number::Rational::from(0_i64))
    );
    assert_eq!(
        cand.values.get(x1.slot()),
        Some(&number::Rational::from(1_i64))
    );
    assert!(out.lp_solves <= 2);

    let mut spec_tight = spec_stop_first;
    spec_tight.cutoff_objective_upper = Some(number::Rational::from(3_i64));
    let out_tight = run_e2e(
        &km,
        &spec_tight,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    assert!(
        out_tight.candidate.is_none(),
        "Position::Last active_slot=1 must strictly reject tie at cutoff=3"
    );
}

#[test]
fn submip_marks_node1_lp_infeasible_for_retry() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let z1 = b.add_continuous(0_i64, 5_i64).expect("z1");
    let z2 = b.add_continuous(0_i64, 5_i64).expect("z2");
    let z3 = b.add_continuous(0_i64, 5_i64).expect("z3");

    b.add_linear(
        [(z1, 2_i64), (z2, 3_i64), (z3, 2_i64), (x0, -10_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("lb_comb");
    b.add_linear(
        [(z1, 1_i64), (z2, 1_i64), (z3, 1_i64)],
        problem::scalar::LinearRange::le(3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("ub_sum");
    b.add_linear(
        [(x1, 1_i64), (x2, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [
            (x0, 1_i64),
            (x1, 1_i64),
            (x2, 1_i64),
            (z1, 1_i64),
            (z2, 1_i64),
            (z3, 1_i64),
        ],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let spec = make_spec(
        vec![(x0, 1)],
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let out = run_e2e(
        &km,
        &spec,
        submip::SubMipSearchMode::Optimality,
        &heur_pol,
        &lp_pol,
        &mut clk,
    );
    assert!(out.candidate.is_none());
    assert!(out.lp_solves <= 1);
    assert!(
        out.presolve_infeasible,
        "Node-1 LP infeasibility must signal infeasible outcome for LNS retry"
    );
}

#[test]
fn zero_objective_submip_branches_feasibility_first_and_reoptimizes_continuous_cols() {
    for n in [4_usize, 8, 12] {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        let x0 = *xs.first().expect("x0");
        let x1 = *xs.get(1).expect("x1");
        let x2 = *xs.get(2).expect("x2");

        b.add_linear(
            [(x0, 2_i64), (x1, 2_i64)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover01");
        b.add_linear(
            [(z, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cont_link");
        b.add_linear(
            xs.iter().map(|&x| (x, 1_i64)).collect::<Vec<_>>(),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("global_min");

        let mut obj_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
        obj_terms.push((z, 7_i64));
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let mut spec = make_spec(
            Vec::new(),
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
        );
        spec.override_objective = Some(Vec::new());
        spec.stop_mode = submip::SubMipStopMode::StopOnFirst;
        let out = run_e2e(
            &km,
            &spec,
            submip::SubMipSearchMode::FeasibilityFirst,
            &heur_pol,
            &lp_pol,
            &mut clk,
        );
        let cand = out
            .candidate
            .expect("zero-objective sub-MIP must find feasible point");
        assert_eq!(cand.source, heur::CandidateSource::Rens);
        assert_eq!(cand.rule, Some(heur::RuleFamily::Rens));
        let z_val = cand.values.get(z.slot()).expect("z val");
        let x2_val = cand.values.get(x2.slot()).expect("x2 val");
        assert_eq!(
            *z_val,
            number::Rational::from(2_i64) - x2_val.clone(),
            "continuous variable z must be re-optimized under original objective (n={n})"
        );
    }
}

#[test]
fn pre_incumbent_nonzero_obj_submip_uses_feasibility_first_and_recovers_across_scales() {
    let lp_pol = policy::LpBridgePolicy::default();
    let heur_pol = policy::HeurPolicy::default();

    for n in [6_usize, 12, 24] {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let z = b.add_continuous(0_i64, 20_i64).expect("z");

        let x0 = *xs.first().expect("x0");
        let x1 = *xs.get(1).expect("x1");
        let x2 = *xs.get(2).expect("x2");

        b.add_linear(
            [(x0, 2_i64), (x1, 2_i64)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pair01");
        b.add_linear(
            [(z, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cont_link");
        b.add_linear(
            xs.iter().map(|&x| (x, 1_i64)).collect::<Vec<_>>(),
            problem::scalar::LinearRange::ge(n as i64 / 2),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("global_min");

        let mut obj_terms: Vec<_> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        obj_terms.push((z, 5_i64));
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let spec = make_spec(
            Vec::new(),
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
        );
        for mode in [
            submip::SubMipSearchMode::FeasibilityFirst,
            submip::SubMipSearchMode::Optimality,
        ] {
            let mut mclk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let out = run_e2e(&km, &spec, mode, &heur_pol, &lp_pol, &mut mclk);
            assert!(
                out.candidate.is_some(),
                "pre-incumbent nonzero-obj submip ({mode:?}) must recover solution for n={n}"
            );
            if let Some(cand) = out.candidate {
                let z_val = cand.values.get(z.slot()).expect("z val");
                let x2_val = cand.values.get(x2.slot()).expect("x2 val");
                assert_eq!(
                    *z_val,
                    number::Rational::from(2_i64) - x2_val.clone(),
                    "continuous z must re-optimize for n={n} ({mode:?})"
                );
            }
        }
    }
}
