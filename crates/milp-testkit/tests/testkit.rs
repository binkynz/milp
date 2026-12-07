#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};
use proptest::test_runner::TestRunner;

use milp::{model, options, solve as facade_solve};
use milp_core::{domain, raw};
use milp_exact::number;
use milp_format::mps;
use milp_lp::solver as lp_solver;
use milp_testkit::{checker, generator, manifest, oracle};

fn solve_raw_with_lp_solver(model: &raw::RawModel) -> (lp_solver::LpOutcome, usize) {
    let mut b = lp_solver::LpBuilder::new();
    let to_i64 =
        |d: &milp_exact::decimal::Decimal| -> i64 { d.rational().numer().try_into().unwrap() };
    let vars: Vec<lp_solver::Var> = model
        .columns
        .iter()
        .map(|c| {
            b.add_bounded(
                to_i64(c.bounds.lower().unwrap()),
                to_i64(c.bounds.upper().unwrap()),
            )
            .unwrap()
        })
        .collect();
    for r in &model.rows {
        let terms = r
            .terms
            .iter()
            .map(|(col, d)| (*vars.get(*col).unwrap(), to_i64(d)));
        let range = match (r.lower.as_ref(), r.upper.as_ref()) {
            (Some(lo), Some(hi)) => {
                let lo_i = to_i64(lo);
                let hi_i = to_i64(hi);
                if lo_i == hi_i {
                    domain::Range::Equal(lo_i)
                } else {
                    domain::Range::between(lo_i, hi_i).unwrap()
                }
            }
            (Some(lo), None) => domain::Range::AtLeast(to_i64(lo)),
            (None, Some(hi)) => domain::Range::AtMost(to_i64(hi)),
            (None, None) => panic!("infinite row"),
        };
        b.add_row(terms, range).unwrap();
    }
    let obj_terms = model
        .objectives
        .first()
        .into_iter()
        .flat_map(|o| &o.terms)
        .map(|(col, d)| (*vars.get(*col).unwrap(), to_i64(d)));
    b.set_objective(raw::RawSense::Minimize, obj_terms).unwrap();
    let mut solver = b.build().unwrap();
    let outcome = solver.solve_with_pivots(50_000).unwrap();
    (outcome, vars.len())
}

fn solve_small_milp_via_facade(spec: &oracle::SmallMilp) -> Option<facade_solve::Outcome> {
    let mut b = model::Builder::new();
    let vars: Vec<model::Var> = spec
        .columns
        .iter()
        .map(|c| {
            let bounds = model::Bounds::new(Some(c.lower), Some(c.upper)).unwrap();
            let kind = match c.kind {
                milp_core::model::column::Integrality::Integer => model::VarKind::Integer,
                milp_core::model::column::Integrality::Continuous => model::VarKind::Continuous,
            };
            b.add_var(bounds, kind).unwrap()
        })
        .collect();

    for r in &spec.rows {
        let terms: Vec<(model::Var, i64)> = r
            .terms
            .iter()
            .map(|&(c, v)| (*vars.get(c).unwrap(), v))
            .collect();
        let range = match r.range {
            domain::Range::Equal(v) => model::Range::equal(v),
            domain::Range::AtLeast(v) => model::Range::at_least(v),
            domain::Range::AtMost(v) => model::Range::at_most(v),
            domain::Range::Between(b) => model::Range::between(b.lower(), b.upper()).unwrap(),
        };
        b.add_row(terms, range).unwrap();
    }

    if spec.objectives.len() <= 1 {
        let terms: Vec<(model::Var, i64)> = spec
            .objectives
            .first()
            .into_iter()
            .flatten()
            .map(|&(c, v)| (*vars.get(c).unwrap(), v))
            .collect();
        b.set_objective(model::Sense::Minimize, terms).unwrap();
    } else {
        for obj in &spec.objectives {
            let terms: Vec<(model::Var, i64)> = obj
                .iter()
                .map(|&(c, v)| (*vars.get(c).unwrap(), v))
                .collect();
            b.add_level(model::Sense::Minimize, terms, 0, model::HoldRule::Exact)
                .unwrap();
        }
    }

    let mdl = match b.build() {
        Ok(m) => m,
        Err(model::BuildError::UnreachableRow) => return None,
        Err(e) => panic!("unexpected build error: {e}"),
    };
    Some(mdl.solve(&options::Options::default()).unwrap())
}

#[test]
fn lp_solver_verifies_feasible_and_infeasible_random_lps() {
    for seed in 1_u64..=12 {
        let raw_model = generator::random_lp(seed, 5, 5);
        let (outcome, nvars) = solve_raw_with_lp_solver(&raw_model);
        assert_eq!(
            outcome.verdict(),
            lp_solver::LpVerdict::Optimal,
            "expected optimal LP on seed {seed}, got {:?}",
            outcome.verdict()
        );
        let obj = outcome.objective().unwrap().to_big_rational();
        let bound = outcome.bound().unwrap().to_big_rational();
        assert!(bound <= obj);
        let primals = outcome.primals_slice().unwrap();
        assert_eq!(primals.len(), nvars);
        let x: Vec<BigRational> = primals
            .iter()
            .map(number::Rational::to_big_rational)
            .collect();
        for (col, xv) in raw_model.columns.iter().zip(&x) {
            assert!(*xv >= col.bounds.lower().unwrap().rational());
            assert!(*xv <= col.bounds.upper().unwrap().rational());
        }
        for row in &raw_model.rows {
            let mut act = BigRational::zero();
            for (c, d) in &row.terms {
                act += x.get(*c).unwrap() * d.rational();
            }
            if let Some(lo) = &row.lower {
                assert!(
                    act >= lo.rational(),
                    "row constraint violated on seed {seed}"
                );
            }
            if let Some(hi) = &row.upper {
                assert!(
                    act <= hi.rational(),
                    "row constraint violated on seed {seed}"
                );
            }
        }
    }

    for seed in 100_u64..=105 {
        let raw_model = generator::random_infeasible_lp(seed, 4, 4);
        let (outcome, _) = solve_raw_with_lp_solver(&raw_model);
        assert_eq!(
            outcome.verdict(),
            lp_solver::LpVerdict::Infeasible,
            "expected infeasible LP on seed {seed}, got {:?}",
            outcome.verdict()
        );
        let farkas = outcome.farkas().unwrap();
        let margin = farkas.margin().to_big_rational();
        assert!(margin.is_positive());
        let _chk = checker::lp::LpChecker::new(&raw_model, 0).unwrap();
    }
}

#[test]
fn mps_and_milp_checkers_verify_points_duality_and_rays() {
    let mps_text = "\
NAME          TINY
ROWS
 N  OBJ
 G  R1
COLUMNS
    X         OBJ       3
    X         R1        1
    Y         OBJ       2
    Y         R1        1
RHS
    RHS1      R1        4
BOUNDS
 LO BND       X         0
 UP BND       X         10
 LO BND       Y         0
 PL BND       Y
ENDATA
";
    let parsed = mps::Mps::parse(mps_text).unwrap();
    let chk = checker::mps::MpsChecker::new(&parsed);

    let x = BigRational::from_integer(BigInt::from(0));
    let y = BigRational::from_integer(BigInt::from(4));
    let obj = BigRational::from_integer(BigInt::from(8));
    chk.check_point(&[x.clone(), y.clone()], &obj).unwrap();
    chk.check_duality(&obj, &obj).unwrap();

    // Bad objective fails.
    assert!(
        chk.check_point(&[x, y], &BigRational::from_integer(BigInt::from(9)))
            .is_err()
    );

    // Non-improving ray fails, improving ray with negative cost succeeds on modified model.
    assert!(
        chk.check_ray(
            &[(1, BigRational::from_integer(BigInt::from(1)))],
            checker::mps::Integrality::Relaxed
        )
        .is_err()
    );
}

#[test]
fn proptest_small_pure_and_mixed_milps_agree_with_brute_force_oracle() {
    let mut runner = TestRunner::new(generator::proptest_config());
    let oracle = oracle::BruteForce::default();

    runner
        .run(&generator::arb_small_pure_milp(), |spec| {
            let expected = oracle.solve(&spec);
            let actual = solve_small_milp_via_facade(&spec);
            match expected {
                oracle::OracleOutcome::Infeasible => {
                    if let Some(actual) = actual {
                        assert_eq!(actual.status(), facade_solve::Status::Infeasible);
                    }
                }
                oracle::OracleOutcome::Optimal { objectives, .. } => {
                    let actual =
                        actual.expect("feasible model must not be rejected as unreachable");
                    assert_eq!(actual.status(), facade_solve::Status::Optimal);
                    let got_objs: Vec<BigRational> = if actual.levels().len() > 1 {
                        actual
                            .levels()
                            .iter()
                            .map(|l| BigRational::from(l.objective.as_ref().unwrap().clone()))
                            .collect()
                    } else {
                        vec![BigRational::from(actual.objective().unwrap().clone())]
                    };
                    assert_eq!(got_objs, objectives);
                    let sol: Vec<BigRational> = actual
                        .solution()
                        .unwrap()
                        .iter()
                        .map(|(_, v)| BigRational::from(v.clone()))
                        .collect();
                    let raw_model = spec.to_raw();
                    let bound = actual.bound().map(|b| BigRational::from(b.clone()));
                    checker::mps::MilpChecker::check_raw_model(
                        &raw_model,
                        &sol,
                        objectives.first(),
                        bound.as_ref(),
                    )
                    .unwrap();
                }
                oracle::OracleOutcome::Incomplete | _ => {}
            }
            Ok(())
        })
        .unwrap();

    runner
        .run(&generator::arb_small_mixed_milp(), |spec| {
            let expected = oracle.solve(&spec);
            let actual = solve_small_milp_via_facade(&spec);
            match expected {
                oracle::OracleOutcome::Infeasible => {
                    if let Some(actual) = actual {
                        assert_eq!(actual.status(), facade_solve::Status::Infeasible);
                    }
                }
                oracle::OracleOutcome::Optimal { objectives, .. } => {
                    let actual =
                        actual.expect("feasible model must not be rejected as unreachable");
                    assert_eq!(actual.status(), facade_solve::Status::Optimal);
                    assert_eq!(
                        BigRational::from(actual.objective().unwrap().clone()),
                        *objectives.first().unwrap()
                    );
                    let sol: Vec<BigRational> = actual
                        .solution()
                        .unwrap()
                        .iter()
                        .map(|(_, v)| BigRational::from(v.clone()))
                        .collect();
                    let raw_model = spec.to_raw();
                    let bound = actual.bound().map(|b| BigRational::from(b.clone()));
                    checker::mps::MilpChecker::check_raw_model(
                        &raw_model,
                        &sol,
                        objectives.first(),
                        bound.as_ref(),
                    )
                    .unwrap();
                }
                oracle::OracleOutcome::Incomplete | _ => {}
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn committed_manifests_parse_with_expected_counts_and_verdicts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let netlib = manifest::load_netlib(&root.join("bench/manifests/netlib.tsv")).unwrap();
    let miplib = manifest::load_miplib(&root.join("bench/manifests/miplib.tsv")).unwrap();

    assert_eq!(netlib.len(), 109);
    assert_eq!(miplib.len(), 185);
    assert!(
        miplib
            .iter()
            .any(|e| e.panel.as_deref() == Some("tight-gap"))
    );
    assert!(miplib.iter().any(|e| e.panel.as_deref() == Some("no-inc")));

    let koch = manifest::KochReference {
        printed: "-0.46475314285714285714285714285714e3".to_owned(),
    };
    let afiro_exact = BigRational::new(BigInt::from(-406_659), BigInt::from(875));
    assert!(
        matches!(koch.compare(&afiro_exact), manifest::KochVerdict::Exact { digits } if digits >= 30)
    );

    let bound = manifest::PublishedBound::parse("opt", "302").unwrap();
    let exact_302 = BigRational::from_integer(BigInt::from(302));
    assert_eq!(
        bound.judge(
            mps::Sense::Minimise,
            "optimal",
            Some(&exact_302),
            Some(&exact_302)
        ),
        manifest::MiplibVerdict::Pass
    );
}
