#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests verifying `heur::submip` paired with `presolve::Presolve`.

use milp_core::space::{self, coord};
use milp_core::{clock, invariant, problem};
use milp_exact::number;
use milp_heur::{self as heur, sub_presolve, submip};
use milp_model::kernel::model;
use milp_model::policy;
use milp_presolve::{self as presolve, postsolve, record as presolve_record};

struct TestPostsolve(postsolve::Postsolve);

impl sub_presolve::SubPostsolve for TestPostsolve {
    fn unmerged_original_column(&self, col: coord::PresolvedCol) -> Option<coord::OrigCol> {
        self.0.unmerged_original_column(col)
    }

    fn try_uncrush_int(&self, values: &[i64]) -> Option<Vec<i64>> {
        self.0
            .try_uncrush(&space::Point::new(values.to_vec()))
            .ok()
            .map(|pt| pt.values().to_vec())
    }

    fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>> {
        self.0.uncrush_rational(values).ok()
    }
}

struct TestSubPresolver;

impl sub_presolve::SubPresolver for TestSubPresolver {
    fn reduce_sub_model(
        &self,
        sub_prob: &problem::Problem,
        pol: policy::PresolvePolicy,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<sub_presolve::SubPresolveOutcome, invariant::Error> {
        match presolve::Presolve::run(sub_prob, pol, space::Acceptance::Every, None, cancel, clock)
        {
            Ok(presolve_record::Outcome::Infeasible { .. }) => {
                Ok(sub_presolve::SubPresolveOutcome::Infeasible)
            }
            Ok(presolve_record::Outcome::Reduced(r)) => {
                Ok(sub_presolve::SubPresolveOutcome::Reduced {
                    problem: r.problem,
                    postsolve: Box::new(TestPostsolve(r.postsolve)),
                    structure: r.structure,
                })
            }
            Ok(presolve_record::Outcome::Stopped(s)) => {
                Ok(sub_presolve::SubPresolveOutcome::Stopped {
                    problem: s.partial.problem,
                    postsolve: Box::new(TestPostsolve(s.partial.postsolve)),
                    structure: s.partial.structure,
                })
            }
            Ok(presolve_record::Outcome::Unchanged {
                postsolve: ps,
                structure: st,
                ..
            }) => Ok(sub_presolve::SubPresolveOutcome::Unchanged {
                postsolve: Box::new(TestPostsolve(*ps)),
                structure: *st,
            }),
            Err(presolve_record::PresolveError::Invariant(inv)) => Err(inv),
            Err(_) => Ok(sub_presolve::SubPresolveOutcome::Skipped),
        }
    }
}

#[test]
fn submip_presolves_indicator_and_solves_with_best_estimate() {
    let mut b = problem::builder::Builder::new();
    let z = b.add_binary().expect("z");
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let y = b.add_continuous(0_i64, 20_i64).expect("y");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    b.add_indicator(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        [(y, 1_i64)],
        problem::scalar::LinearRange::ge(4_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("ind");
    b.add_linear(
        [(y, 1_i64), (z, -4_i64), (x0, -2_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("link");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(z, 5_i64), (x0, 3_i64), (x1, 1_i64), (y, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let spec = submip::SubMipSpec::from_fixed(
        vec![(z, 0)],
        heur::CandidateSource::Rens,
        Some(heur::RuleFamily::Rens),
    );
    let runner = milp_search::SearchSubSolveRunner::new();
    let cand = sub_presolve::run_submip_with_presolver(
        &km,
        &spec,
        sub_presolve::SubSolveHooks {
            presolver: &TestSubPresolver,
            runner: Some(&runner),
        },
        &heur_pol,
        &lp_pol,
        None,
        &mut clk,
    )
    .expect("ok")
    .expect("candidate");
    assert_eq!(cand.objective, number::Rational::from(1_i64));
}

#[test]
fn submip_returns_none_when_coupled_presolve_or_propagation_detects_infeasibility() {
    let mut b = problem::builder::Builder::new();
    let x0 = b
        .add_column(
            problem::column::Column::bounded(0_i64, 10_i64, problem::column::Integrality::Integer)
                .expect("x0 col"),
        )
        .expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_binary().expect("z");
    let w = b.add_binary().expect("w");

    b.add_linear(
        [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("eq0");
    b.add_linear(
        [(x0, 1_i64), (w, -9_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("link");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64), (z, 10_i64), (w, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();

    let spec = submip::SubMipSpec::from_fixed(
        vec![(z, 0), (w, 1)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );

    let runner = milp_search::SearchSubSolveRunner::new();
    let cand = sub_presolve::run_submip_with_presolver(
        &km,
        &spec,
        sub_presolve::SubSolveHooks {
            presolver: &TestSubPresolver,
            runner: Some(&runner),
        },
        &heur_pol,
        &lp_pol,
        None,
        &mut clk,
    )
    .expect("coupled infeasible submip should return Ok(None)");
    assert!(cand.is_none());
}
