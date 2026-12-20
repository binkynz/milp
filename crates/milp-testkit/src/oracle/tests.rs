use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::domain;
use milp_core::problem::{column, objective};

use super::{
    BruteForce, ColumnSpec, HoldSpec, LpBoundCheck, ObjectiveSpec, OptimalLpWitness, OracleOutcome,
    RowSpec, SmallMilp, verify_lp_infeasible_exact, verify_lp_optimal_exact, verify_lp_ray_exact,
};

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

#[test]
fn pure_integer_oracle_solves_small_mip() {
    let mip = SmallMilp {
        name: "tiny".to_owned(),
        columns: vec![
            ColumnSpec {
                lower: 0,
                upper: 1,
                kind: column::Integrality::Integer,
            },
            ColumnSpec {
                lower: 0,
                upper: 3,
                kind: column::Integrality::Integer,
            },
        ],
        rows: vec![RowSpec {
            terms: vec![(0, 2), (1, 1)],
            range: domain::Range::AtLeast(3),
        }],
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![ObjectiveSpec {
            sense: objective::Sense::Minimize,
            terms: vec![(0, 5), (1, 2)],
            offset: 0,
            hold: HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    assert!(mip.to_problem().is_some());
    let out = BruteForce::default().solve_pure_integer(&mip);
    assert_eq!(
        out,
        OracleOutcome::Optimal {
            objectives: vec![rat(6, 1)],
            values: vec![rat(0, 1), rat(3, 1)],
        }
    );
}

#[test]
fn exact_lp_verifiers_accept_valid_witnesses() {
    let bounds = [LpBoundCheck::AtLeast(0), LpBoundCheck::AtLeast(0)];
    let rows = [RowSpec {
        terms: vec![(0, 1), (1, 1)],
        range: domain::Range::AtLeast(2),
    }];
    let witness = OptimalLpWitness {
        sense: objective::Sense::Minimize,
        bounds: &bounds,
        rows: &rows,
        costs: &[1, 3],
        objective: &rat(2, 1),
        safe_dual_bound: &rat(2, 1),
        primals: &[rat(2, 1), rat(0, 1)],
        duals: Some(&[rat(1, 1)]),
        reduced_costs: Some(&[Some(rat(0, 1)), Some(rat(2, 1))]),
    };
    assert_eq!(verify_lp_optimal_exact(&witness), Ok(()));

    let inf_rows = [RowSpec {
        terms: vec![(0, 1), (1, 1)],
        range: domain::Range::AtMost(-1),
    }];
    assert_eq!(
        verify_lp_infeasible_exact(&bounds, &inf_rows, &rat(1, 1), &[rat(-1, 1)]),
        Ok(())
    );

    assert_eq!(
        verify_lp_ray_exact(
            objective::Sense::Minimize,
            &bounds,
            &rows,
            &[-1, 1],
            &[1, 0]
        ),
        Ok(())
    );
}
