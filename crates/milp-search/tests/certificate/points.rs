use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::space::point;
use milp_core::testing::{lexicographic, mixed};
use milp_search::certificate::problem as stated;

// The drawn programs checked, and the most points of a program's widened boxes enumerated.
const SEEDS: u64 = 40;
const MOST: usize = 20_000;

// A proof states a point only where the problem it states holds it: on every point of each drawn
// program's boxes widened by one each way, the stated problem holds the point exactly when the
// enumerating checker finds it in every box and meeting every row.
#[test]
fn a_point_is_held_by_the_stated_problem_exactly_when_it_meets_every_box_and_row() {
    let (mut held, mut refused) = (0_u64, 0_u64);
    for seed in 0..SEEDS {
        let Some(problem) = mixed::Mixed::draw(seed).problem() else {
            continue;
        };
        let Some((level, _)) = problem.objectives().levels().next() else {
            continue;
        };
        let Some(stated) = stated::Problem::of(&problem, level, &[]) else {
            continue;
        };
        let widths: Vec<(i64, i64)> = problem
            .columns()
            .iter()
            .map(|(_, listed)| {
                let bounds = listed.bounds();
                (bounds.lower() - 1, bounds.upper() + 1)
            })
            .collect();
        let count = widths.iter().try_fold(1_usize, |count, (lower, upper)| {
            usize::try_from(upper - lower + 1)
                .ok()
                .and_then(|width| count.checked_mul(width))
                .filter(|count| *count <= MOST)
        });
        if count.is_none() {
            continue;
        }
        let grid = widths
            .iter()
            .fold(vec![Vec::new()], |points: Vec<Vec<i64>>, (lower, upper)| {
                points
                    .iter()
                    .flat_map(|point| {
                        (*lower..=*upper)
                            .map(|value| point.iter().copied().chain([value]).collect())
                    })
                    .collect()
            });
        let checker = lexicographic::Lexicographic::new(&problem);
        for values in grid {
            let exact: Vec<BigRational> = values
                .iter()
                .map(|value| BigRational::from_integer(BigInt::from(*value)))
                .collect();
            let meets = checker.meets(&point::Point::new(values));
            assert_eq!(stated.holds(&exact), meets, "seed {seed}: {exact:?}");
            match meets {
                true => held += 1,
                false => refused += 1,
            }
        }
    }
    eprintln!("points held {held}, refused {refused}");
    assert!(held > 0 && refused > 0, "held {held}, refused {refused}");
}
