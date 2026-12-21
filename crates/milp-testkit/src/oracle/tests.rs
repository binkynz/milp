use milp_core::domain;
use milp_core::problem::{column, objective};

fn rat(n: i64, d: i64) -> num_rational::BigRational {
    num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
}

#[test]
fn pure_integer_oracle_solves_small_mip() {
    let mip = super::SmallMilp {
        name: "tiny".to_owned(),
        columns: vec![
            super::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: column::Integrality::Integer,
            },
            super::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: column::Integrality::Integer,
            },
        ],
        rows: vec![super::RowSpec {
            terms: vec![(0, 2), (1, 1)],
            range: domain::Range::AtLeast(3),
        }],
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![super::ObjectiveSpec {
            sense: objective::Sense::Minimize,
            terms: vec![(0, 5), (1, 2)],
            offset: 0,
            hold: super::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    assert!(mip.to_problem().is_some());
    let out = super::BruteForce::default().solve_pure_integer(&mip);
    assert_eq!(
        out,
        super::OracleOutcome::Optimal {
            objectives: vec![rat(6, 1)],
            values: vec![rat(0, 1), rat(3, 1)],
        }
    );
}

#[test]
fn exact_lp_verifiers_accept_valid_witnesses() {
    let bounds = [
        super::LpBoundCheck::AtLeast(0),
        super::LpBoundCheck::AtLeast(0),
    ];
    let rows = [super::RowSpec {
        terms: vec![(0, 1), (1, 1)],
        range: domain::Range::AtLeast(2),
    }];
    let witness = super::OptimalLpWitness {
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
    assert_eq!(super::verify_lp_optimal_exact(&witness), Ok(()));

    let inf_rows = [super::RowSpec {
        terms: vec![(0, 1), (1, 1)],
        range: domain::Range::AtMost(-1),
    }];
    assert_eq!(
        super::verify_lp_infeasible_exact(&bounds, &inf_rows, &rat(1, 1), &[rat(-1, 1)]),
        Ok(())
    );

    assert_eq!(
        super::verify_lp_ray_exact(
            objective::Sense::Minimize,
            &bounds,
            &rows,
            &[-1, 1],
            &[1, 0]
        ),
        Ok(())
    );
}
