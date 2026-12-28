//! Tests of the lifting components against direct arbitrary-precision computations.

use num_bigint::{BigInt, BigUint, Sign};
use proptest::prelude::*;

use super::bound::max_steps;
use super::euclid::Euclid;
use super::evaluate::{Evaluator, LEAF};
use super::factor::{Factor, Side};
use super::field::{Field, Prime31};
use super::residual::Residuals;
use super::{Factorization, Problem, lift};
use crate::integer::Mersenne61;
use crate::linear::matrix::{Matrix, Row};
use crate::linear::{Options, ScaledSolution, markowitz};

fn matrix(rows: &[&[i64]]) -> Matrix {
    let rows = rows.iter();
    Matrix::new(
        rows.map(|row| Row::from_words(row.iter().copied().enumerate()))
            .collect(),
    )
}

fn big(values: &[i64]) -> Vec<BigInt> {
    values.iter().copied().map(BigInt::from).collect()
}

/// The residue of `value` in `[0, p)`.
fn residue<F: Field>(value: &BigInt) -> BigInt {
    let modulus = BigInt::from(F::MODULUS);
    ((value % &modulus) + &modulus) % modulus
}

fn check_field<F: Field>(value: u128, other: u64) {
    let modulus = u128::from(F::MODULUS);
    let (quotient, remainder) = F::div_rem(value);
    assert_eq!(quotient, value / modulus);
    assert_eq!(u128::from(remainder.value()), value % modulus);

    let second = F::reduce(u128::from(other));
    let exact = |value: BigInt| residue::<F>(&value);
    let (x, y) = (
        BigInt::from(remainder.value()),
        BigInt::from(second.value()),
    );
    assert_eq!(BigInt::from((remainder * second).value()), exact(&x * &y));
    assert_eq!(BigInt::from((remainder - second).value()), exact(&x - &y));
    assert_eq!(BigInt::from((-remainder).value()), exact(-x));
    match remainder.inverse() {
        Some(inverse) => assert!(remainder * inverse == F::ONE),
        None => assert!(remainder == F::ZERO),
    }
}

#[test]
fn field_operations_hold_at_the_boundaries() {
    for modulus in [Mersenne61::MODULUS, Prime31::MODULUS] {
        let modulus = u128::from(modulus);
        for value in [
            0,
            1,
            modulus - 1,
            modulus,
            modulus + 1,
            2 * modulus - 1,
            modulus * modulus - 1,
            modulus * modulus,
            u128::MAX,
        ] {
            for other in [0, 1, u64::MAX, Prime31::MODULUS - 1] {
                check_field::<Mersenne61>(value, other);
                check_field::<Prime31>(value, other);
            }
        }
    }
}

fn check_evaluation<F: Field>(digits: &[u64]) {
    let digits: Vec<F> = digits
        .iter()
        .map(|&digit| F::reduce(u128::from(digit)))
        .collect();
    let expected = digits.iter().rev().fold(BigInt::ZERO, |value, digit| {
        value * F::MODULUS + digit.value()
    });
    assert_eq!(Evaluator::new().evaluate(&digits), expected);
}

#[test]
fn evaluation_handles_extreme_digits_at_every_split() {
    for length in (0..140).chain([LEAF * 2 - 1, LEAF * 2, LEAF * 2 + 1, LEAF * 5]) {
        for digit in [0, 1] {
            let digits = vec![digit; length];
            check_evaluation::<Mersenne61>(&digits);
            check_evaluation::<Prime31>(&digits);
        }
        check_evaluation::<Mersenne61>(&vec![Mersenne61::MODULUS - 1; length]);
        check_evaluation::<Prime31>(&vec![Prime31::MODULUS - 1; length]);
    }
}

fn check_factor<F: Field + std::fmt::Debug>(matrix: &Matrix, constants: &[F]) {
    let factor = Factor::<F>::new(matrix, &mut Options::new())
        .unwrap()
        .unwrap();
    let mut work = Vec::new();
    for (side, matrix) in [
        (Side::Primal, matrix.clone()),
        (Side::Transposed, matrix.transpose()),
    ] {
        // Stale contents must not matter.
        let mut solution = vec![F::ONE; constants.len()];
        factor
            .solve(side, constants, &mut work, &mut solution)
            .unwrap();
        for (row, constant) in matrix.rows().iter().zip(constants) {
            let total: BigInt = row
                .narrow()
                .iter()
                .map(|&(column, value)| BigInt::from(value) * solution.get(column).unwrap().value())
                .sum();
            assert_eq!(residue::<F>(&total), BigInt::from(constant.value()));
        }
    }
}

#[test]
fn factors_solve_both_sides_with_fill_in_and_cancellation() {
    // The second step cancels entries, and the arrow shape would fill in with a poor order.
    let cancelling = matrix(&[&[1, 1, 1, 0], &[1, 1, 2, 3], &[1, 2, 1, 5], &[2, 3, 2, 7]]);
    let arrow = matrix(&[
        &[9, 1, 1, 1, 1],
        &[1, 9, 0, 0, 0],
        &[1, 0, 9, 0, 0],
        &[1, 0, 0, 9, 0],
        &[1, 0, 0, 0, 9],
    ]);
    for (matrix, constants) in [(cancelling, [3, 0, 7, 11, 0]), (arrow, [1, 2, 3, 4, 5])] {
        let constants = constants.iter().take(matrix.dimension());
        let first: Vec<Mersenne61> = constants
            .clone()
            .map(|&value| Mersenne61::new(value))
            .collect();
        let second: Vec<Prime31> = constants
            .map(|&value| Prime31::from_reduced(value))
            .collect();
        check_factor(&matrix, &first);
        check_factor(&matrix, &second);
    }
}

#[test]
fn an_arrow_matrix_factors_without_fill_in() {
    let unknowns = 200;
    let rows = (0..unknowns)
        .map(|index| {
            if index == 0 {
                Row::from_words((0..unknowns).map(|column| (column, 3)))
            } else {
                Row::from_words([(0, 1), (index, 7)].into_iter())
            }
        })
        .collect();
    let matrix = Matrix::new(rows);
    let factor = Factor::<Mersenne61>::new(&matrix, &mut Options::new())
        .unwrap()
        .unwrap();
    assert_eq!(factor.entries(), matrix.entries());
}

#[test]
fn a_prime_dividing_the_determinant_yields_no_factor() {
    let first = i64::try_from(Mersenne61::MODULUS).unwrap();
    let second = i64::try_from(Prime31::MODULUS).unwrap();
    let factor = |rows: &[&[i64]]| Factorization::new(&matrix(rows), &mut Options::new()).unwrap();
    assert!(matches!(
        factor(&[&[3, 1], &[1, 1]]),
        Some(Factorization::First(_))
    ));
    // Determinant `first`, hidden behind entries that are nonzero modulo the prime.
    assert!(matches!(
        factor(&[&[first + 1, 1], &[1, 1]]),
        Some(Factorization::Second(_))
    ));
    assert!(factor(&[&[first, 0], &[1, second]]).is_none());
}

#[test]
fn both_primes_lift_the_same_solution() {
    let matrix = matrix(&[&[2, -7, 1], &[0, 3, 5], &[-4, 1, 9]]);
    let constants = big(&[1, i64::MIN, 17]);
    let problem = Problem {
        matrix: &matrix,
        constants: &constants,
        hint: None,
    };
    let expected = markowitz::solve(&matrix, &constants, &mut Options::new())
        .unwrap()
        .solution;
    assert_eq!(lift_modulo::<Mersenne61>(&problem), Some(expected.clone()));
    assert_eq!(lift_modulo::<Prime31>(&problem), Some(expected.clone()));

    // Hints that are right, useless, or longer than the solution change only the running time.
    for hint in [
        expected.denominator().clone(),
        BigInt::from(1_009),
        BigInt::from(5).pow(900),
    ] {
        let hinted = Problem {
            hint: Some(&hint),
            ..problem
        };
        assert_eq!(lift_modulo::<Mersenne61>(&hinted), Some(expected.clone()));
    }
}

fn lift_modulo<F: Field>(problem: &Problem<'_>) -> Option<ScaledSolution> {
    let factor = Factor::<F>::new(problem.matrix, &mut Options::new())
        .unwrap()
        .unwrap();
    lift::lift(&factor, Side::Primal, problem, &mut Options::new()).unwrap()
}

/// `det = (2^62)^8`, and the solution needs all of it.
#[test]
fn the_step_bound_covers_the_largest_solution() {
    let unknowns = 8_usize;
    let base = 1_i64 << 62;
    // Each unknown is `1 / base` of the previous one.
    let rows = (0..unknowns)
        .map(|index| {
            let previous = index.checked_sub(1).map(|column| (column, -1));
            Row::from_words([(index, base)].into_iter().chain(previous))
        })
        .collect();
    let matrix = Matrix::new(rows);
    let mut constants = vec![BigInt::ZERO; unknowns];
    *constants.first_mut().unwrap() = BigInt::from(1);
    let steps = max_steps::<Mersenne61>(&matrix, &constants);
    assert!((17..=20).contains(&steps), "{steps}");
    let problem = Problem {
        matrix: &matrix,
        constants: &constants,
        hint: None,
    };
    let lifted = lift_modulo::<Mersenne61>(&problem).unwrap();
    assert_eq!(*lifted.denominator(), BigInt::from(1) << (62 * unknowns));
}

#[test]
fn residuals_reject_digits_that_do_not_solve_the_system() {
    let matrix = matrix(&[&[2]]);
    for constant in [BigInt::from(6), BigInt::from(6) << 200] {
        let mut residuals = Residuals::new(&[constant]);
        assert!(residuals.advance(&matrix, &[Mersenne61::new(2)]).is_none());
    }
    let mut residuals = Residuals::new(&big(&[6]));
    residuals.advance(&matrix, &[Mersenne61::new(3)]).unwrap();
    assert!(residuals.is_zero());
}

/// Euclid's algorithm one plain step at a time.
fn plain_fraction(
    residue: &BigUint,
    modulus: &BigUint,
    numerator_bound: &BigUint,
    denominator_bound: &BigUint,
) -> Option<(BigInt, BigInt)> {
    let signed = |value: &BigUint| BigInt::from(value.clone());
    let (mut larger, mut smaller) = (signed(modulus), signed(residue));
    let (mut previous, mut current) = (BigInt::ZERO, BigInt::from(1));
    while smaller.magnitude() > numerator_bound {
        let quotient = &larger / &smaller;
        let next = larger - &quotient * &smaller;
        (larger, smaller) = (smaller, next);
        let next = previous - &quotient * &current;
        (previous, current) = (current, next);
    }
    if current.magnitude() > denominator_bound {
        return None;
    }
    Some(if current.sign() == Sign::Minus {
        (-smaller, -current)
    } else {
        (smaller, current)
    })
}

fn any_magnitude() -> impl Strategy<Value = BigUint> {
    let digit = prop_oneof![4 => any::<u32>(), 1 => Just(0), 1 => Just(u32::MAX)];
    prop::collection::vec(digit, 1..70).prop_map(BigUint::new)
}

proptest! {
    #[test]
    fn field_operations_match_exact_arithmetic(value: u128, other: u64) {
        check_field::<Mersenne61>(value, other);
        check_field::<Prime31>(value, other);
    }

    #[test]
    fn evaluation_matches_plain_horner(
        digits in prop::collection::vec(any::<u64>(), 0..700),
    ) {
        check_evaluation::<Mersenne61>(&digits);
        check_evaluation::<Prime31>(&digits);
    }

    #[test]
    fn signed_residues_match(value: i128, shift in 0_u32..200) {
        prop_assert_eq!(
            BigInt::from(Prime31::from_i128(value).value()),
            residue::<Prime31>(&BigInt::from(value))
        );
        let long = BigInt::from(value) << shift;
        prop_assert_eq!(
            BigInt::from(Mersenne61::from_bigint(&long).value()),
            residue::<Mersenne61>(&long)
        );
        prop_assert_eq!(
            BigInt::from(Prime31::from_bigint(&long).value()),
            residue::<Prime31>(&long)
        );
    }

    /// Every bound stops the batched run at the same remainder as single steps.
    #[test]
    fn batched_euclid_matches_single_steps(
        modulus in any_magnitude(),
        residue in any_magnitude(),
        shift in 0_u64..2_300,
    ) {
        let modulus: BigUint = modulus + 2_u32;
        let residue = residue % &modulus;
        let numerator: BigUint = &modulus >> shift;
        let found = Euclid::default().fraction(&residue, &modulus, &numerator, &modulus);
        prop_assert_eq!(found, plain_fraction(&residue, &modulus, &numerator, &modulus));
    }

    #[test]
    fn small_fractions_are_recovered_in_lowest_terms(
        numerator in any::<i128>(),
        denominator in 1_i128..,
    ) {
        let expected = crate::rational::Rational::new(numerator, denominator).unwrap();
        let prime = BigInt::from(Mersenne61::MODULUS);
        prop_assume!(&*expected.denominator() % &prime != BigInt::ZERO);
        let modulus = prime.pow(5);
        let inverse = expected
            .denominator()
            .modpow(&(&modulus / &prime * (&prime - 1) - 1), &modulus);
        let residue = &*expected.numerator() * inverse % &modulus;
        let residue = (residue + &modulus) % &modulus;
        let bound = (modulus.magnitude() >> 1_u32).sqrt();
        let found =
            Euclid::default().fraction(residue.magnitude(), modulus.magnitude(), &bound, &bound);
        prop_assert_eq!(
            found,
            Some((expected.numerator().into_owned(), expected.denominator().into_owned()))
        );
    }
}
