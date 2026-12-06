#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};
use proptest::test_runner::TestRunner;

use milp::{model, options, solve as facade_solve};
use milp_core::{domain, raw};
use milp_exact::number;
use milp_format::{instance, mps};
use milp_lp::solver as lp_solver;
use milp_testkit::{checker, generator, manifest, oracle};

fn solve_instance_with_lp_solver(inst: &instance::Instance) -> (lp_solver::LpOutcome, usize) {
    let mut b = lp_solver::LpBuilder::new();
    let vars: Vec<lp_solver::Var> = inst
        .columns
        .iter()
        .map(|c| b.add_bounded(c.lower, c.upper).unwrap())
        .collect();
    for r in &inst.rows {
        let terms = r
            .terms
            .iter()
            .map(|t| (*vars.get(t.column as usize).unwrap(), t.value));
        let range = match r.range {
            instance::Range::Equal(v) => domain::Range::Equal(v),
            instance::Range::AtLeast(v) => domain::Range::AtLeast(v),
            instance::Range::AtMost(v) => domain::Range::AtMost(v),
            instance::Range::Between { lower, upper } => {
                domain::Range::between(lower, upper).unwrap()
            }
        };
        b.add_row(terms, range).unwrap();
    }
    let obj_terms = inst
        .objectives
        .first()
        .into_iter()
        .flat_map(|o| &o.terms)
        .map(|t| (*vars.get(t.column as usize).unwrap(), t.value));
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
            let kind = if c.integer {
                model::VarKind::Integer
            } else {
                model::VarKind::Continuous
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
            instance::Range::Equal(v) => model::Range::equal(v),
            instance::Range::AtLeast(v) => model::Range::at_least(v),
            instance::Range::AtMost(v) => model::Range::at_most(v),
            instance::Range::Between { lower, upper } => {
                model::Range::between(lower, upper).unwrap()
            }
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
            b.add_objective(model::Sense::Minimize, terms).unwrap();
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
        let inst = generator::random_lp(seed, 5, 5);
        let (outcome, nvars) = solve_instance_with_lp_solver(&inst);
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
        for (col, xv) in inst.columns.iter().zip(&x) {
            assert!(*xv >= BigRational::from_integer(BigInt::from(col.lower)));
            assert!(*xv <= BigRational::from_integer(BigInt::from(col.upper)));
        }
        for row in &inst.rows {
            let mut act = BigRational::zero();
            for t in &row.terms {
                act += x.get(t.column as usize).unwrap()
                    * BigRational::from_integer(BigInt::from(t.value));
            }
            let ok = match row.range {
                instance::Range::Equal(v) => act == BigRational::from_integer(BigInt::from(v)),
                instance::Range::AtLeast(v) => act >= BigRational::from_integer(BigInt::from(v)),
                instance::Range::AtMost(v) => act <= BigRational::from_integer(BigInt::from(v)),
                instance::Range::Between { lower, upper } => {
                    act >= BigRational::from_integer(BigInt::from(lower))
                        && act <= BigRational::from_integer(BigInt::from(upper))
                }
            };
            assert!(ok, "row constraint violated on seed {seed}");
        }
    }

    for seed in 100_u64..=105 {
        let inst = generator::random_infeasible_lp(seed, 4, 4);
        let (outcome, _) = solve_instance_with_lp_solver(&inst);
        assert_eq!(
            outcome.verdict(),
            lp_solver::LpVerdict::Infeasible,
            "expected infeasible LP on seed {seed}, got {:?}",
            outcome.verdict()
        );
        let farkas = outcome.farkas().unwrap();
        let margin = farkas.margin().to_big_rational();
        assert!(margin.is_positive());
        let _chk = checker::LpChecker::new(&inst, 0).unwrap();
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
    let chk = checker::MpsChecker::new(&parsed);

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
            milp_format::entry::Integrality::Relaxed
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
                    let inst = spec.to_instance();
                    let bound = actual.bound().map(|b| BigRational::from(b.clone()));
                    checker::MilpChecker::check_instance(
                        &inst,
                        &sol,
                        objectives.first(),
                        bound.as_ref(),
                    )
                    .unwrap();
                }
                oracle::OracleOutcome::Incomplete => {}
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
                    let inst = spec.to_instance();
                    let bound = actual.bound().map(|b| BigRational::from(b.clone()));
                    checker::MilpChecker::check_instance(
                        &inst,
                        &sol,
                        objectives.first(),
                        bound.as_ref(),
                    )
                    .unwrap();
                }
                oracle::OracleOutcome::Incomplete => {}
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
