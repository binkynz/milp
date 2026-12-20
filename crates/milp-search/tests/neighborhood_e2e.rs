#![allow(clippy::expect_used)]

//! End-to-end LNS neighborhood and polishing tests executed through [`SearchSubSolveRunner`].

use milp_core::{clock, problem, space};
use milp_exact::number;
use milp_heur::heur::{self, polish, pool, suite};
use milp_model::kernel::{metrics, model, regime};
use milp_model::policy;
use milp_search::search::SearchSubSolveRunner;

fn run_rule(
    km: &model::Model,
    rule: heur::RuleFamily,
    rel: Option<&space::Relaxed>,
    entries: &[heur::PrimalCandidate],
    heur_pol: policy::HeurPolicy,
    lp_pol: policy::LpBridgePolicy,
    clk: &mut clock::DetClock,
) -> Option<heur::PrimalCandidate> {
    let mut s = suite::HeurSuite::new(heur_pol, lp_pol);
    for c in entries {
        s.pool.insert(km, c.clone());
    }
    let m = metrics::Metrics::new();
    let reg = regime::SearchRegime::from_f64_bounds_and_metrics(
        (!entries.is_empty()).then_some(1e9),
        None,
        None,
        &m,
        0,
        regime::RegimeConfig::default(),
    );
    let runner = SearchSubSolveRunner::new();
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: km,
        relaxation: rel,
        structure: None,
        regime: reg,
        metrics: &m,
        stage_budget_sub_ticks: None,
        cancel: None,
        selected_rules: Some(std::slice::from_ref(&rule)),
        active_slot: 0,
        sub_presolver: None,
        sub_solver: Some(&runner),
    };
    let mut found = s.run_stage(req, clk).expect("stage ok");
    found.pop()
}

#[test]
fn polish_improves_suboptimal_incumbent_via_submip() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
    b.add_linear(
        vars.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    let obj: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut p = pool::CandidatePool::new(4);
    let inc = vec![
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::one(),
    ];
    p.insert(
        &km,
        heur::PrimalCandidate {
            values: inc.clone(),
            objective: number::Rational::from(9_i64),
            source: heur::CandidateSource::Rounding,
            rule: Some(heur::RuleFamily::Rounding),
        },
    );

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let runner = SearchSubSolveRunner::new();
    let improved = polish::run_polish(
        &km,
        polish::PolishRequest {
            pool: &p,
            incumbent: Some(&inc),
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            cfg: polish::PolishConfig {
                mode: policy::PolishMode::On,
                ..Default::default()
            },
            sub_presolver: None,
            sub_solver: Some(&runner),
        },
        None,
        &mut clk,
    )
    .expect("polish ok")
    .expect("improved solution");
    assert!(improved.objective < number::Rational::from(9_i64));
}

#[test]
fn rins_crossover_dins_local_branching_and_proximity_run_cleanly() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
    b.add_linear(
        vars.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    let obj: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut heur_pol = policy::HeurPolicy::default();
    heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(300);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let inc_high = heur::PrimalCandidate {
        values: vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
        ],
        objective: number::Rational::from(11_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let inc_alt = heur::PrimalCandidate {
        values: vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
        ],
        objective: number::Rational::from(7_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

    for rule in [
        heur::RuleFamily::Rins,
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ] {
        let got = run_rule(
            &km,
            rule,
            Some(&rel),
            std::slice::from_ref(&inc_high),
            heur_pol,
            lp_pol,
            &mut clk,
        );
        assert!(got.is_some(), "{rule:?} must improve inc_high");
    }

    for rule in [heur::RuleFamily::Crossover, heur::RuleFamily::Dins] {
        let got = run_rule(
            &km,
            rule,
            Some(&rel),
            &[inc_high.clone(), inc_alt.clone()],
            heur_pol,
            lp_pol,
            &mut clk,
        );
        assert!(got.is_some(), "{rule:?} must improve pool");
    }
}

#[test]
fn rens_and_rins_incrementally_propagate_fractional_conflicts_without_infeasible_submip() {
    for n in [6_usize, 12_usize] {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.chunks_exact(2) {
            if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                b.add_linear(
                    [(x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::eq(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair eq");
            }
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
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
        let rel = space::Relaxed::new(vec![0.8_f64; n]);

        let rens = run_rule(
            &km,
            heur::RuleFamily::Rens,
            Some(&rel),
            &[],
            heur_pol,
            lp_pol,
            &mut clk,
        );
        assert!(
            rens.is_some(),
            "RENS must propagate incrementally and solve n={n}"
        );

        let inc_vals: Vec<_> = (0..n)
            .map(|i| {
                if i % 2 == 1 {
                    number::Rational::one()
                } else {
                    number::Rational::zero()
                }
            })
            .collect();
        let inc_obj = (0..n)
            .filter(|i| i % 2 == 1)
            .map(|i| i64::try_from((i % 3) + 1).unwrap_or(1))
            .sum::<i64>();
        let inc = heur::PrimalCandidate {
            values: inc_vals,
            objective: number::Rational::from(inc_obj),
            source: heur::CandidateSource::Rounding,
            rule: Some(heur::RuleFamily::Rounding),
        };
        let rins = run_rule(
            &km,
            heur::RuleFamily::Rins,
            Some(&rel),
            &[inc],
            heur_pol,
            lp_pol,
            &mut clk,
        );
        assert!(
            rins.is_some(),
            "RINS must propagate incrementally and improve n={n}"
        );
    }
}

#[test]
fn rins_crossover_and_dins_recover_sub_unit_continuous_improvements() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_linear(
        [(x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("c1");
    b.add_linear(
        [(z, 2_i64), (x2, -1_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [
            (x0, 2_i64),
            (x1, 4_i64),
            (x2, 3_i64),
            (x3, 4_i64),
            (z, 1_i64),
        ],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut heur_pol = policy::HeurPolicy::default();
    heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(250);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let inc_6 = heur::PrimalCandidate {
        values: vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::zero(),
        ],
        objective: number::Rational::from(6_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let partner = heur::PrimalCandidate {
        values: vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::one(),
        ],
        objective: number::Rational::from(10_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let rel = space::Relaxed::new(vec![1.0, 0.0, 0.8, 0.2, 0.4]);
    let expected_obj = number::Rational::new(11_i128, 2_i128).expect("rational");

    let rins = run_rule(
        &km,
        heur::RuleFamily::Rins,
        Some(&rel),
        std::slice::from_ref(&inc_6),
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("rins must recover 5.5 improvement");
    assert_eq!(rins.objective, expected_obj);

    for rule in [heur::RuleFamily::Crossover, heur::RuleFamily::Dins] {
        let got = run_rule(
            &km,
            rule,
            Some(&rel),
            &[inc_6.clone(), partner.clone()],
            heur_pol,
            lp_pol,
            &mut clk,
        )
        .expect("must recover 5.5 improvement");
        assert_eq!(got.objective, expected_obj, "{rule:?}");
    }
}

#[test]
fn local_branching_and_proximity_support_general_bounded_integers() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0_i64, 5_i64).expect("x0");
    let x1 = b.add_integer(-2_i64, 4_i64).expect("x1");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(3_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("sum");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 3_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let inc = heur::PrimalCandidate {
        values: vec![number::Rational::from(3_i64), number::Rational::from(2_i64)],
        objective: number::Rational::from(12_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    for rule in [
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ] {
        let got = run_rule(
            &km,
            rule,
            None,
            std::slice::from_ref(&inc),
            heur_pol,
            lp_pol,
            &mut clk,
        )
        .expect("must improve general integer incumbent");
        assert!(got.objective < number::Rational::from(12_i64), "{rule:?}");
    }
}

#[test]
fn rins_runs_with_single_free_integer_and_continuous_column() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_linear(
        [(z, 1_i64), (x1, -4_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 5_i64), (x1, 1_i64), (z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut heur_pol = policy::HeurPolicy::default();
    heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(500);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let inc_worse = heur::PrimalCandidate {
        values: vec![
            number::Rational::one(),
            number::Rational::one(),
            number::Rational::from(4_i64),
        ],
        objective: number::Rational::from(10_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let rel_worse = space::Relaxed::new(vec![1.0_f64, 0.2_f64, 0.8_f64]);
    let cand = run_rule(
        &km,
        heur::RuleFamily::Rins,
        Some(&rel_worse),
        &[inc_worse],
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("RINS must run when free_ints == 1");
    assert_eq!(cand.objective, number::Rational::from(5_i64));
}

#[test]
fn rens_drops_soft_fixings_before_interval_tightenings_on_node1_lp_infeasibility() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");
    let x4 = b.add_binary().expect("x4");
    let y = b.add_integer(0_i64, 5_i64).expect("y");
    let z1 = b.add_continuous(0_i64, 5_i64).expect("z1");
    let z2 = b.add_continuous(0_i64, 5_i64).expect("z2");
    let z3 = b.add_continuous(0_i64, 5_i64).expect("z3");

    b.add_linear(
        [
            (z1, 2_i64),
            (z2, 3_i64),
            (z3, 2_i64),
            (x0, -5_i64),
            (x1, -5_i64),
        ],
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
        [
            (x0, 1_i64),
            (x1, 1_i64),
            (x2, 1_i64),
            (x3, 1_i64),
            (x4, 1_i64),
        ],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("cov");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64), (y, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
    )
    .expect("y_cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [
            (x0, 1_i64),
            (x1, 1_i64),
            (x2, 2_i64),
            (x3, 2_i64),
            (x4, 2_i64),
            (y, 1_i64),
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
    let mut heur_pol = policy::HeurPolicy::default();
    heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(250);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let rel = space::Relaxed::new(vec![0.8, 0.8, 0.5, 0.5, 0.5, 2.5, 0.0, 0.0, 0.0]);
    let cand = run_rule(
        &km,
        heur::RuleFamily::Rens,
        Some(&rel),
        &[],
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("RENS retry must recover after dropping soft fixings");
    let y_val = cand.values.get(y.slot()).expect("y value");
    assert!(
        *y_val >= number::Rational::from(2_i64) && *y_val <= number::Rational::from(3_i64),
        "Retry 1 must preserve [fl, ce] interval tightening on y (got {y_val})"
    );
}

#[test]
fn rens_unfixes_objective_bound_column_before_giving_up_across_scales() {
    let lp_pol = policy::LpBridgePolicy::default();
    let heur_pol = policy::HeurPolicy::default();

    for n in [6_usize, 12, 24] {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let w0 = b.add_binary().expect("w0");
        let w1 = b.add_binary().expect("w1");
        let w2 = b.add_binary().expect("w2");
        let z = b.add_integer(0_i64, 4_i64).expect("z");

        for &x in &xs {
            b.add_linear(
                [(x, 1_i64), (z, -1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("x_bound");
        }
        for (a, c) in [(w0, w1), (w1, w2), (w0, w2)] {
            b.add_linear(
                [(a, 1_i64), (c, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("tri");
        }
        b.add_linear(
            [(w0, 2_i64), (w1, 2_i64), (w2, 2_i64), (z, -3_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut rel_vals = vec![0.0_f64; n];
        rel_vals.extend_from_slice(&[0.5_f64, 0.5_f64, 0.5_f64, 0.0_f64]);
        let rel = space::Relaxed::new(rel_vals);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let cand = run_rule(
            &km,
            heur::RuleFamily::Rens,
            Some(&rel),
            &[],
            heur_pol,
            lp_pol,
            &mut clk,
        )
        .expect("RENS must unfix objective-bearing z=0 and find solution");
        let z_val = cand.values.get(z.slot()).expect("z value");
        assert!(
            *z_val >= number::Rational::from(1_i64),
            "feasible solution must have z >= 1 for n={n} (got {z_val})"
        );
    }
}

#[test]
fn rens_halves_past_two_infeasible_retries_under_clock_budget() {
    let mut b = problem::builder::Builder::new();
    let n = 16_usize;
    let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
    let w0 = b.add_binary().expect("w0");
    let w1 = b.add_binary().expect("w1");
    let w2 = b.add_binary().expect("w2");
    let s = b.add_binary().expect("s");
    let obj = b.add_binary().expect("obj");

    for (idx, &x) in xs.iter().enumerate() {
        for _ in 0..=idx {
            b.add_linear(
                [(x, 1_i64), (s, 1_i64)],
                problem::scalar::LinearRange::le(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("lock_pad");
        }
    }
    let blocker = *xs.get(2).expect("x2");
    for (a, c) in [(w0, w1), (w1, w2), (w0, w2)] {
        b.add_linear(
            [(a, 1_i64), (c, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("tri");
    }
    b.add_linear(
        [(w0, 2_i64), (w1, 2_i64), (w2, 2_i64), (blocker, 1_i64)],
        problem::scalar::LinearRange::le(4_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("couple");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(obj, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut rel_vals = vec![1.0_f64; n];
    rel_vals.extend_from_slice(&[0.5_f64, 0.5_f64, 0.5_f64, 0.0_f64, 0.5_f64]);
    let rel = space::Relaxed::new(rel_vals);

    let cand = run_rule(
        &km,
        heur::RuleFamily::Rens,
        Some(&rel),
        &[],
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("RENS must halve past 2 infeasible retries to drop blocker x2");
    let x2_val = cand.values.get(blocker.slot()).expect("x2 value");
    assert_eq!(*x2_val, number::Rational::zero());
}

#[test]
fn rens_present_incumbent_mode_preserves_optimality_and_recovers_optimum() {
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
    .expect("cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 2_i64), (x2, 5_i64), (x3, 7_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let rel = space::Relaxed::new(vec![1.0_f64, 0.5_f64, 0.5_f64, 0.0_f64]);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let inc = heur::PrimalCandidate {
        values: vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
        ],
        objective: number::Rational::from(12_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let cand = run_rule(
        &km,
        heur::RuleFamily::Rens,
        Some(&rel),
        &[inc],
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("RENS present-incumbent mode must recover optimum");
    assert_eq!(cand.objective, number::Rational::from(3_i64));
}

#[test]
fn crossover_leaves_free_core_and_relaxes_high_agreement_across_scales() {
    let lp_pol = policy::LpBridgePolicy::default();
    let heur_pol = policy::HeurPolicy::default();

    for n in [8_usize, 16, 32] {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        b.add_linear(
            [(y0, 1_i64), (y1, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pair");
        let mut terms = vec![(y0, 3_i64), (y1, 3_i64)];
        for (idx, &x) in xs.iter().enumerate() {
            if idx + 1 == n {
                terms.push((x, 10_i64));
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let mut best_vals = vec![number::Rational::zero(); n];
        *best_vals.get_mut(n - 1).expect("last") = number::Rational::one();
        best_vals.extend_from_slice(&[number::Rational::one(), number::Rational::zero()]);
        let best = heur::PrimalCandidate {
            values: best_vals,
            objective: number::Rational::from(13_i64),
            source: heur::CandidateSource::Rounding,
            rule: Some(heur::RuleFamily::Rounding),
        };

        let mut partner_vals = vec![number::Rational::zero(); n];
        *partner_vals.get_mut(n - 1).expect("last") = number::Rational::one();
        partner_vals.extend_from_slice(&[number::Rational::zero(), number::Rational::one()]);
        let partner = heur::PrimalCandidate {
            values: partner_vals,
            objective: number::Rational::from(13_i64),
            source: heur::CandidateSource::Rounding,
            rule: Some(heur::RuleFamily::Rounding),
        };

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let cand = run_rule(
            &km,
            heur::RuleFamily::Crossover,
            None,
            &[best, partner],
            heur_pol,
            lp_pol,
            &mut clk,
        )
        .expect("Crossover must free high-cost agreed x_{n-1} to improve");
        assert_eq!(cand.objective, number::Rational::from(3_i64));
    }
}

#[test]
fn local_branching_improves_fractional_continuous_objective_without_cutoff_row() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_linear(
        [(z, 2_i64), (x1, -1_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 5_i64), (x1, 4_i64), (z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let inc = heur::PrimalCandidate {
        values: vec![
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
        ],
        objective: number::Rational::from(5_i64),
        source: heur::CandidateSource::Rounding,
        rule: Some(heur::RuleFamily::Rounding),
    };
    let cand = run_rule(
        &km,
        heur::RuleFamily::LocalBranching,
        None,
        &[inc],
        heur_pol,
        lp_pol,
        &mut clk,
    )
    .expect("LocalBranching must recover sub-unit continuous improvement");
    assert_eq!(
        cand.objective,
        number::Rational::new(9_i128, 2_i128).expect("4.5")
    );
}

#[test]
fn rens_recovers_half_fractional_and_counts_all_fixed_completion_lp() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..8).map(|_| b.add_binary().expect("bin")).collect();
    b.add_linear(
        vars.iter().map(|&c| (c, 1_i64)),
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    let obj: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        obj,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    for val in [0.5_f64, 0.8_f64] {
        let rel = space::Relaxed::new(vec![val; 8]);
        let res = run_rule(
            &km,
            heur::RuleFamily::Rens,
            Some(&rel),
            &[],
            heur_pol,
            lp_pol,
            &mut clk,
        );
        assert!(res.is_some(), "RENS must recover for rel={val}");
    }
}

#[test]
fn rens_mixed_integral_relaxation_completes_continuous_column() {
    let mut mb = problem::builder::Builder::new();
    let x0 = mb.add_binary().expect("x0");
    let x1 = mb.add_binary().expect("x1");
    let z = mb.add_continuous(0_i64, 20_i64).expect("z");
    mb.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    mb.add_linear(
        [(x0, 2_i64), (x1, 3_i64), (z, -3_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    mb.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 2_i64), (z, 4_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let mprob = mb.build().expect("mprob");
    let mkm = model::Model::from_problem(&mprob).expect("mkm");
    let mrel = space::Relaxed::new(vec![1.0_f64, 0.0_f64, 0.667_f64]);
    let mut mclk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let cand = run_rule(
        &mkm,
        heur::RuleFamily::Rens,
        Some(&mrel),
        &[],
        policy::HeurPolicy::default(),
        policy::LpBridgePolicy::default(),
        &mut mclk,
    )
    .expect("RENS must complete mixed integral relaxation");
    assert_eq!(
        cand.objective,
        number::Rational::new(11_i128, 3_i128).expect("11/3")
    );
}
