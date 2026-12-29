//! Exact linear solves checked against the caller's own data.
//!
//! Matrices are written densely here and handed over as sparse rows. Residuals are evaluated in
//! separate arithmetic, and singularity is decided by an independent fraction-free elimination.

#![cfg(feature = "bigint")]

use std::cmp::Ordering;
use std::sync::atomic::{self, AtomicBool};

use milp_exact::Rational;
use milp_exact::integer::Mersenne61;
use milp_exact::linear::{
    Coefficient, DixonPolicy, Error, Limit, Options, ScaledSolution, SquareSystem,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use proptest::prelude::*;
use proptest::sample::Index;

/// Dense rows.
type Matrix<T> = Vec<Vec<T>>;

/// A choice of method.
type Mode = (DixonPolicy, Limit);

/// Lifting with elimination as the fallback.
const DEFAULT: Mode = (DixonPolicy::UnlimitedOnly, Limit::Unlimited);
/// Lifting alone: elimination would exceed the limit at its first step.
const LIFTING: Mode = (DixonPolicy::AlwaysFirst, Limit::Steps(0));
/// Elimination alone, since bounded solves do not lift by default.
const ELIMINATION: Mode = bounded(u64::MAX);

const MODES: [Mode; 3] = [DEFAULT, LIFTING, ELIMINATION];

/// The first modulus of the lifting method.
const FIRST_PRIME: i64 = (1 << 61) - 1;

const fn bounded(steps: u64) -> Mode {
    (DixonPolicy::UnlimitedOnly, Limit::Steps(steps))
}

fn options<'a>((dixon, limit): Mode) -> Options<'a> {
    Options::new().with_dixon(dixon).with_limit(limit)
}

fn big(values: &[i64]) -> Vec<BigInt> {
    values.iter().copied().map(BigInt::from).collect()
}

fn widen(rows: &[Vec<i64>]) -> Matrix<BigInt> {
    rows.iter().map(|row| big(row)).collect()
}

fn transpose<T: Clone>(rows: &[Vec<T>]) -> Matrix<T> {
    (0..rows.len())
        .map(|column| {
            rows.iter()
                .filter_map(|row| row.get(column).cloned())
                .collect()
        })
        .collect()
}

fn dot(first: &[BigInt], second: &[BigInt]) -> BigInt {
    first.iter().zip(second).map(|(a, b)| a * b).sum()
}

fn image(rows: &[Vec<BigInt>], vector: &[BigInt]) -> Vec<BigInt> {
    rows.iter().map(|row| dot(row, vector)).collect()
}

fn product(first: &[Vec<BigInt>], second: &[Vec<BigInt>]) -> Matrix<BigInt> {
    let columns = transpose(second);
    first.iter().map(|row| image(&columns, row)).collect()
}

/// Builds a system from the nonzero entries of dense rows.
fn system<T>(rows: &[Vec<T>], constants: &[T::Constant]) -> Result<SquareSystem<T>, Error>
where
    T: Coefficient + Clone + PartialEq + From<i32>,
{
    let zero = T::from(0);
    let sparse: Vec<Vec<(usize, T)>> = rows
        .iter()
        .map(|row| {
            let entries = row.iter().cloned().enumerate();
            entries.filter(|(_, value)| *value != zero).collect()
        })
        .collect();
    SquareSystem::new(rows.len(), &sparse, constants)
}

/// Whether `rows * x == constants` holds for a solution over its least common denominator.
fn solves(rows: &[Vec<BigInt>], constants: &[BigInt], solution: &ScaledSolution) -> bool {
    let (numerators, denominator) = (solution.numerators(), solution.denominator());
    let shared = numerators
        .iter()
        .fold(denominator.clone(), |shared, value| {
            num_integer::Integer::gcd(&shared, value)
        });
    let scaled: Vec<BigInt> = constants.iter().map(|value| value * denominator).collect();
    *denominator > BigInt::ZERO
        && shared == BigInt::from(1)
        && numerators.len() == rows.len()
        && image(rows, numerators) == scaled
}

fn exact(value: &Rational) -> BigRational {
    BigRational::new(
        value.numerator().into_owned(),
        value.denominator().into_owned(),
    )
}

/// Whether `rows * solution == constants` holds over the rationals.
fn solves_rationals(rows: &[Vec<Rational>], constants: &[Rational], solution: &[Rational]) -> bool {
    solution.len() == rows.len()
        && rows.iter().zip(constants).all(|(row, constant)| {
            let terms = row.iter().zip(solution).map(|(a, x)| exact(a) * exact(x));
            terms.sum::<BigRational>() == exact(constant)
        })
}

/// Decides singularity by eliminating the first remaining column until none is left.
fn is_singular(mut rows: Matrix<BigInt>) -> bool {
    while !rows.is_empty() {
        let pivot = rows
            .iter()
            .position(|row| row.first().is_some_and(|value| *value != BigInt::ZERO));
        let Some(pivot) = pivot.map(|index| rows.swap_remove(index)) else {
            return true;
        };
        let Some((lead, source)) = pivot.split_first() else {
            return true;
        };
        for row in &mut rows {
            let factor = row.remove(0);
            for (value, other) in row.iter_mut().zip(source) {
                *value = &*value * lead - &factor * other;
            }
        }
    }
    false
}

/// Zero, small, extreme, and prime entries.
fn coefficient() -> impl Strategy<Value = i64> + Clone {
    prop_oneof![
        6 => Just(0),
        6 => -9_i64..=9,
        1 => any::<i64>(),
        1 => Just(FIRST_PRIME),
    ]
}

fn side(size: usize) -> impl Strategy<Value = Vec<BigInt>> {
    prop::collection::vec(-1000_i64..=1000, size).prop_map(|values| big(&values))
}

/// A sparse matrix, singular or not, with a right-hand side for it and one for its transpose.
fn sparse_system() -> impl Strategy<Value = (Matrix<i64>, Vec<BigInt>, Vec<BigInt>)> {
    (1_usize..=7).prop_flat_map(|size| {
        let row = prop::collection::vec(coefficient(), size);
        (prop::collection::vec(row, size), side(size), side(size))
    })
}

/// A nonsingular matrix with two right-hand sides: a dominant diagonal and up to three more
/// entries a row, in shuffled order.
fn regular_system() -> impl Strategy<Value = (Matrix<i64>, Vec<BigInt>, Vec<BigInt>)> {
    (2_usize..=16).prop_flat_map(|size| {
        let row = (
            300_i64..=400,
            prop::collection::vec((0..size, -99_i64..=99), 3),
        );
        let rows = prop::collection::vec(row, size).prop_map(move |rows| {
            let mut dense = Matrix::new();
            for (index, (lead, others)) in rows.into_iter().enumerate() {
                let entry = |column| {
                    let own = if column == index { lead } else { 0 };
                    let added = others.iter().filter(|(place, _)| *place == column);
                    own + added.map(|(_, value)| value).sum::<i64>()
                };
                dense.push((0..size).map(entry).collect());
            }
            dense
        });
        (rows.prop_shuffle(), side(size), side(size))
    })
}

/// A lower triangular matrix with the given diagonal and small entries below it.
fn lower_triangular(diagonal: Vec<BigInt>) -> impl Strategy<Value = Matrix<BigInt>> {
    let size = diagonal.len();
    let below = prop::collection::vec(prop::collection::vec(-9_i64..=9, size), size);
    below.prop_map(move |below| {
        let mut rows = Matrix::new();
        for (index, (row, lead)) in below.iter().zip(&diagonal).enumerate() {
            let entry = |(column, &value): (usize, &i64)| match column.cmp(&index) {
                Ordering::Less => BigInt::from(value),
                Ordering::Equal => lead.clone(),
                Ordering::Greater => BigInt::ZERO,
            };
            rows.push(row.iter().enumerate().map(entry).collect());
        }
        rows
    })
}

/// A dense matrix whose determinant is exactly `determinant`, with two right-hand sides.
fn with_determinant(
    determinant: u64,
) -> impl Strategy<Value = (Matrix<BigInt>, Vec<BigInt>, Vec<BigInt>)> {
    (2_usize..=8, any::<Index>()).prop_flat_map(move |(size, place)| {
        let ones = vec![BigInt::from(1); size];
        let mut diagonal = ones.clone();
        if let Some(entry) = diagonal.get_mut(place.index(size)) {
            *entry = BigInt::from(determinant);
        }
        let matrix = (lower_triangular(diagonal), lower_triangular(ones))
            .prop_map(|(lower, upper)| product(&lower, &transpose(&upper)));
        (matrix, side(size), side(size))
    })
}

/// The outcome of a solve and the work it reported, in order.
fn trace<T: Coefficient>(
    system: &SquareSystem<T>,
    mode: Mode,
    cancel: &AtomicBool,
) -> (Result<Vec<Rational>, Error>, Vec<u64>) {
    let mut reports = Vec::new();
    let mut count = |work| reports.push(work);
    let settings = options(mode)
        .with_cancel(cancel)
        .with_work_counter(&mut count);
    let solved = system.solve(settings).map(|solved| solved.solution);
    (solved, reports)
}

proptest! {
    #[test]
    fn methods_agree_on_sparse_integer_systems((rows, primal, dual) in sparse_system()) {
        let wide = widen(&rows);
        let system = system(&rows, &primal).unwrap();
        let default = system.solve_pair(&dual, options(DEFAULT));
        let eliminated = system.solve_pair(&dual, options(ELIMINATION));
        if is_singular(wide.clone()) {
            prop_assert_eq!(default, Err(Error::Singular));
            prop_assert_eq!(eliminated, Err(Error::Singular));
            prop_assert_eq!(system.solve(options(DEFAULT)), Err(Error::Singular));
            return Ok(());
        }
        let (default, eliminated) = (default.unwrap().solution, eliminated.unwrap().solution);
        prop_assert!(solves(&wide, &primal, &default.primal));
        prop_assert!(solves(&transpose(&wide), &dual, &default.dual));
        let alone = system.solve_scaled(options(DEFAULT)).unwrap().solution;
        prop_assert_eq!(&alone, &default.primal);
        prop_assert_eq!(default, eliminated);
    }

    #[test]
    fn lifting_solves_regular_systems_without_elimination(
        (rows, primal, dual) in regular_system(),
    ) {
        let wide = widen(&rows);
        let system = system(&rows, &primal).unwrap();
        let lifted = system.solve_pair(&dual, options(LIFTING)).unwrap();
        prop_assert_eq!(lifted.markowitz_ops, 0);
        let pair = lifted.solution;
        prop_assert!(solves(&wide, &primal, &pair.primal));
        prop_assert!(solves(&transpose(&wide), &dual, &pair.dual));
        // Both solutions evaluate the same bilinear form in the two right-hand sides.
        prop_assert_eq!(
            dot(&dual, pair.primal.numerators()) * pair.dual.denominator(),
            dot(&primal, pair.dual.numerators()) * pair.primal.denominator()
        );
        let eliminated = system.solve_pair(&dual, options(ELIMINATION)).unwrap();
        prop_assert_eq!(pair, eliminated.solution);
    }

    #[test]
    fn methods_agree_on_sparse_rational_systems(
        (rows, constants, _) in sparse_system(),
        denominators in prop::collection::vec(1_i64..=1_000_000, 7 * 8),
    ) {
        let mut denominators = big(&denominators).into_iter();
        let mut ratio = |value: BigInt| {
            Rational::from_bigints(value, denominators.next().unwrap()).unwrap()
        };
        let rows: Matrix<Rational> = widen(&rows)
            .into_iter()
            .map(|row| row.into_iter().map(&mut ratio).collect())
            .collect();
        let constants: Vec<Rational> = constants.into_iter().map(ratio).collect();
        let system = system(&rows, &constants).unwrap();
        let default = system.solve(options(DEFAULT)).map(|solved| solved.solution);
        let eliminated = system.solve(options(ELIMINATION)).map(|solved| solved.solution);
        prop_assert_eq!(&default, &eliminated);
        match default {
            Ok(solution) => prop_assert!(solves_rationals(&rows, &constants, &solution)),
            Err(error) => prop_assert_eq!(error, Error::Singular),
        }
    }

    /// Interpolation recovers the coefficients of the polynomial that produced the values.
    #[test]
    fn vandermonde_systems_recover_the_polynomial(
        nodes in prop::collection::btree_set(-60_i64..=60, 1..=10),
        coefficients in prop::collection::vec(any::<i64>(), 10),
    ) {
        let coefficients = big(coefficients.get(..nodes.len()).unwrap());
        let rows: Matrix<BigInt> = nodes
            .iter()
            .map(|&node| (0_u32..).take(nodes.len()).map(|e| BigInt::from(node).pow(e)).collect())
            .collect();
        let system = system(&rows, &image(&rows, &coefficients)).unwrap();
        let moments = image(&transpose(&rows), &coefficients);
        let expected = (coefficients, BigInt::from(1));
        for mode in [DEFAULT, ELIMINATION] {
            let pair = system.solve_pair(&moments, options(mode)).unwrap().solution;
            prop_assert_eq!(&pair.primal.into_parts(), &expected);
            prop_assert_eq!(&pair.dual.into_parts(), &expected);
        }
    }

    /// Large cancelling entries with determinant one leave no room for any rounding.
    #[test]
    fn unimodular_systems_have_integral_solutions((rows, primal, dual) in with_determinant(1)) {
        let system = system(&rows, &primal).unwrap();
        for mode in [LIFTING, ELIMINATION] {
            let pair = system.solve_pair(&dual, options(mode)).unwrap().solution;
            prop_assert_eq!(pair.primal.denominator(), &BigInt::from(1));
            prop_assert_eq!(pair.dual.denominator(), &BigInt::from(1));
            prop_assert!(solves(&rows, &primal, &pair.primal));
            prop_assert!(solves(&transpose(&rows), &dual, &pair.dual));
        }
    }

    /// The last row repeats the first except for one entry, which differs by one.
    #[test]
    fn nearly_dependent_rows_are_solved_exactly(
        (mut rows, primal, dual) in regular_system(),
        place in any::<Index>(),
    ) {
        let mut twin = rows.first().unwrap().clone();
        *twin.get_mut(place.index(rows.len())).unwrap() += 1;
        *rows.last_mut().unwrap() = twin;
        let wide = widen(&rows);
        let system = system(&rows, &primal).unwrap();
        let default = system.solve_pair(&dual, options(DEFAULT)).map(|solved| solved.solution);
        let eliminated = system.solve_pair(&dual, options(ELIMINATION));
        prop_assert_eq!(&default, &eliminated.map(|solved| solved.solution));
        if let Ok(pair) = default {
            prop_assert!(solves(&wide, &primal, &pair.primal));
            prop_assert!(solves(&transpose(&wide), &dual, &pair.dual));
        } else {
            prop_assert_eq!(default, Err(Error::Singular));
            prop_assert!(is_singular(wide));
        }
    }

    /// The matrix is singular modulo the first prime, and lifting must still finish on its own.
    #[test]
    fn a_determinant_equal_to_the_first_prime_still_lifts(
        (rows, primal, dual) in with_determinant(Mersenne61::MODULUS),
    ) {
        let system = system(&rows, &primal).unwrap();
        let lifted = system.solve_pair(&dual, options(LIFTING)).unwrap();
        prop_assert_eq!(lifted.markowitz_ops, 0);
        prop_assert!(solves(&rows, &primal, &lifted.solution.primal));
        prop_assert!(solves(&transpose(&rows), &dual, &lifted.solution.dual));
        let eliminated = system.solve_pair(&dual, options(ELIMINATION)).unwrap();
        prop_assert_eq!(lifted.solution, eliminated.solution);
    }

    /// The reports before the flag is raised are those of an undisturbed solve.
    #[test]
    fn a_flag_raised_by_the_counter_stops_the_solve(
        (rows, constants, _) in regular_system(),
        stop in any::<Index>(),
    ) {
        let system = system(&rows, &constants).unwrap();
        for mode in MODES {
            let flag = AtomicBool::new(false);
            let (solved, full) = trace(&system, mode, &flag);
            prop_assert!(solved.is_ok());
            // Nothing polls the flag after the last report.
            prop_assert!(full.len() > 1);
            let stop = 1 + stop.index(full.len() - 1);
            let mut seen = Vec::new();
            let mut count = |work| {
                seen.push(work);
                flag.store(seen.len() >= stop, atomic::Ordering::Relaxed);
            };
            let settings = options(mode).with_cancel(&flag).with_work_counter(&mut count);
            prop_assert_eq!(system.solve(settings), Err(Error::Cancelled));
            prop_assert_eq!(Some(seen.as_slice()), full.get(..stop));
        }
    }

    #[test]
    fn reported_work_repeats_exactly((rows, constants, _) in regular_system()) {
        let first = system(&rows, &constants).unwrap();
        // The order in which a caller lists the entries of a row is irrelevant.
        let reversed: Vec<Vec<(usize, i64)>> = rows
            .iter()
            .map(|row| row.iter().copied().enumerate().rev().collect())
            .collect();
        let second = SquareSystem::new(rows.len(), &reversed, &constants).unwrap();
        let flag = AtomicBool::new(false);
        for mode in MODES {
            let reference = trace(&first, mode, &flag);
            prop_assert!(reference.1.iter().all(|&work| work > 0));
            prop_assert_eq!(&trace(&first, mode, &flag), &reference);
            prop_assert_eq!(&trace(&second, mode, &flag), &reference);
            // This also compares the elimination step counts.
            prop_assert_eq!(first.solve(options(mode)), second.solve(options(mode)));
        }
    }

    #[test]
    fn the_step_limit_is_exact((rows, primal, dual) in regular_system(), cut in any::<Index>()) {
        let system = system(&rows, &primal).unwrap();
        let full = system.solve(options(ELIMINATION)).unwrap();
        let steps = full.markowitz_ops;
        prop_assert_eq!(system.solve(options(bounded(steps))), Ok(full));
        let flag = AtomicBool::new(false);
        let short = u64::try_from(cut.index(usize::try_from(steps).unwrap().max(1))).unwrap();
        for limit in [Some(short), steps.checked_sub(1)].into_iter().flatten() {
            if limit < steps {
                let (stopped, reports) = trace(&system, bounded(limit), &flag);
                prop_assert_eq!(stopped, Err(Error::LimitReached));
                // A step over the limit is neither taken nor reported.
                prop_assert!(reports.iter().sum::<u64>() <= limit);
            }
        }

        // The two solves of a pair share one limit.
        let pair = system.solve_pair(&dual, options(ELIMINATION)).unwrap();
        let steps = pair.markowitz_ops;
        prop_assert_eq!(system.solve_pair(&dual, options(bounded(steps))), Ok(pair));
        if let Some(limit) = steps.checked_sub(1) {
            let stopped = system.solve_pair(&dual, options(bounded(limit)));
            prop_assert_eq!(stopped, Err(Error::LimitReached));
        }
    }
}

/// The solution for a right-hand side of ones is integral, and its entries sum to the squared
/// order.
#[test]
fn scaled_hilbert_systems_are_solved_exactly() {
    for size in [1_u32, 2, 5, 9, 14, 20] {
        let scale = (1..2 * size).fold(BigInt::from(1), |scale, value| {
            num_integer::Integer::lcm(&scale, &BigInt::from(value))
        });
        let rows: Matrix<BigInt> = (1..=size)
            .map(|row| (0..size).map(|column| &scale / (row + column)).collect())
            .collect();
        let constants = vec![scale; rows.len()];
        let system = system(&rows, &constants).unwrap();
        let lifted = system.solve_pair(&constants, options(LIFTING)).unwrap();
        assert_eq!(lifted.markowitz_ops, 0);
        let pair = lifted.solution;
        assert!(solves(&rows, &constants, &pair.primal));
        assert_eq!(*pair.primal.denominator(), BigInt::from(1));
        let total: BigInt = pair.primal.numerators().iter().sum();
        assert_eq!(total, BigInt::from(size * size));
        // The matrix is symmetric.
        assert_eq!(pair.primal, pair.dual);
        let eliminated = system.solve_pair(&constants, options(ELIMINATION)).unwrap();
        assert_eq!(pair, eliminated.solution);
    }
}

/// The gap between the two rows shrinks below anything a float can hold.
#[test]
fn nearly_parallel_rational_rows_are_solved_exactly() {
    for exponent in [1_u32, 60, 200, 1100] {
        let power = BigInt::from(1) << exponent;
        let gap = Rational::from_bigints(BigInt::from(1), power.clone()).unwrap();
        let rows = [
            vec![Rational::ONE, Rational::ONE],
            vec![Rational::ONE, &Rational::ONE + &gap],
        ];
        let system = system(&rows, &[Rational::ONE, Rational::ZERO]).unwrap();
        let expected = [Rational::from(&power + 1), Rational::from(-power)];
        for mode in [LIFTING, ELIMINATION] {
            assert_eq!(system.solve(options(mode)).unwrap().solution, expected);
        }
    }
}

#[test]
fn a_raised_flag_cancels_before_any_work() {
    let rows = widen(&[vec![2, 1], vec![1, 3]]);
    let constants = big(&[1, 1]);
    let system = system(&rows, &constants).unwrap();
    let flag = AtomicBool::new(true);
    for mode in MODES {
        let cancelled = (Err(Error::Cancelled), Vec::new());
        assert_eq!(trace(&system, mode, &flag), cancelled);
        let pair = system.solve_pair(&constants, options(mode).with_cancel(&flag));
        assert_eq!(pair, Err(Error::Cancelled));
    }
    // The solver only reads the flag, so lowering it makes the same system solvable again.
    flag.store(false, atomic::Ordering::Relaxed);
    assert!(trace(&system, DEFAULT, &flag).0.is_ok());
}
