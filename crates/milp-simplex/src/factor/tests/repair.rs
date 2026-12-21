//! Tests for basis singularity repair during LU factorisation.

use milp_core::index::{self, Key as _};

use super::harness;
use crate::factor;
use crate::slot;

#[test]
fn duplicate_columns_are_repaired() {
    let problem = harness::small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 2), (1, 2), (2, -1)],
            &[(0, 1), (1, 1)],
        ],
    );
    let mut basic = index::Vec::new();
    basic.push(problem.var(0));
    basic.push(problem.var(1));
    basic.push(problem.var(problem.structurals + 2));

    let mut factor = problem.factor();
    let factor::Factorised::Repaired { replacements } =
        factor.factorise(&mut basic, &problem.matrix).unwrap()
    else {
        panic!("duplicate columns factorised as complete");
    };

    assert_eq!(
        replacements,
        vec![(slot::Position::from_slot(1), problem.var(1))]
    );
    assert_eq!(
        basic.values(),
        &[
            problem.var(0),
            problem.var(problem.structurals + 1),
            problem.var(problem.structurals + 2),
        ]
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(3));
}

#[test]
fn column_emptied_by_logicals_is_repaired() {
    let problem = harness::small(&[(0, 1), (0, 1)], &[&[(0, 1)], &[(1, 1)]]);
    let mut basic = index::Vec::new();
    basic.push(problem.var(problem.structurals));
    basic.push(problem.var(0));

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Repaired {
            replacements: vec![(slot::Position::from_slot(1), problem.var(0))],
        }
    );
    assert_eq!(
        basic.get(slot::Position::from_slot(1)),
        Some(&problem.var(problem.structurals + 1))
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(4));
}

#[test]
fn rank_one_block_is_repaired_twice() {
    let problem = harness::small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1), (1, 2), (2, 3)],
            &[(0, 1), (1, 2), (2, 3)],
            &[(0, 1), (1, 2), (2, 3)],
        ],
    );
    let mut basic = index::Vec::new();
    for column in 0..3 {
        basic.push(problem.var(column));
    }

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Repaired {
            replacements: vec![
                (slot::Position::from_slot(1), problem.var(1)),
                (slot::Position::from_slot(2), problem.var(2)),
            ],
        }
    );
    assert_eq!(
        basic.values(),
        &[
            problem.var(0),
            problem.var(problem.structurals + 1),
            problem.var(problem.structurals + 2),
        ]
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(5));
}

#[test]
fn duplicated_generator_column_is_repaired() {
    let generated = harness::Problem::generated();
    let mut repaired = 0;

    for (seed, problem) in (300_u64..).zip(&generated) {
        let mut rng = harness::Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let structural = basic
            .iter()
            .find(|&(_, var)| var.slot() < problem.structurals as usize)
            .map_or(problem.var(0), |(_, &var)| var);
        let others: Vec<slot::Position> = basic
            .iter()
            .filter(|&(_, &var)| var != structural)
            .map(|(position, _)| position)
            .collect();
        let copies = if others.len() == basic.count() as usize {
            2
        } else {
            1
        };
        assert!(others.len() >= copies, "{}: too few rows", problem.name);
        for &position in others.iter().take(copies) {
            *basic.get_mut(position).unwrap() = structural;
        }

        let mut factor = problem.factor();
        let outcome = factor.factorise(&mut basic, &problem.matrix).unwrap();
        assert!(
            matches!(
                outcome,
                factor::Factorised::Repaired { ref replacements } if !replacements.is_empty()
            ),
            "{}: {outcome:?}",
            problem.name
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
        repaired += 1;
    }

    assert_eq!(repaired, generated.len());
}
