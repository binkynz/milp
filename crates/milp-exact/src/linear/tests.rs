//! Tests of the public linear solver: validation, agreement of both methods, and exact residuals.

use std::sync::atomic::{AtomicBool, Ordering};

use num_bigint::BigInt;
use proptest::prelude::*;

use super::{Coefficient, DixonPolicy, Error, Limit, Options, ScaledSolution, SquareSystem};
use crate::integer::Mersenne61;
use crate::rational::Rational;

/// Sparse rows as a caller writes them.
type Rows<T> = Vec<Vec<(usize, T)>>;

const FIRST_PRIME: i64 = (1 << 61) - 1;
const SECOND_PRIME: i64 = (1 << 61) - 31;

fn ratio(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn big(values: &[i64]) -> Vec<BigInt> {
    values.iter().copied().map(BigInt::from).collect()
}

fn sparse(rows: &[&[i64]]) -> Rows<i64> {
    rows.iter()
        .map(|row| row.iter().copied().enumerate().collect())
        .collect()
}

fn system<T: Coefficient>(rows: &Rows<T>, constants: &[T::Constant]) -> SquareSystem<T> {
    SquareSystem::new(rows.len(), rows, constants).unwrap()
}

fn dixon<'a>() -> Options<'a> {
    Options::new()
        .with_dixon(DixonPolicy::AlwaysFirst)
        .with_limit(Limit::Steps(0))
}

fn markowitz<'a>() -> Options<'a> {
    Options::new().with_limit(Limit::Steps(u64::MAX))
}

/// Checks `rows * x == constants` in rational arithmetic, from the caller's own data.
fn assert_solves(rows: &Rows<Rational>, constants: &[Rational], solution: &[Rational]) {
    assert_eq!(solution.len(), rows.len());
    for (row, constant) in rows.iter().zip(constants) {
        let total = row.iter().fold(Rational::ZERO, |total, (column, value)| {
            total + value * solution.get(*column).unwrap()
        });
        assert_eq!(total, *constant);
    }
}

fn assert_integers_solve(rows: &Rows<i64>, constants: &[BigInt], solution: &ScaledSolution) {
    assert!(*solution.denominator() > BigInt::ZERO);
    let rows: Rows<Rational> = rows
        .iter()
        .map(|row| row.iter().map(|&(at, value)| (at, value.into())).collect())
        .collect();
    let constants: Vec<Rational> = constants.iter().cloned().map(Rational::from).collect();
    assert_solves(&rows, &constants, &solution.to_rationals());
}

fn transpose(rows: &Rows<i64>) -> Rows<i64> {
    let mut columns = vec![Vec::new(); rows.len()];
    for (index, row) in rows.iter().enumerate() {
        for &(column, value) in row {
            columns.get_mut(column).unwrap().push((index, value));
        }
    }
    columns
}

/// Deterministic pseudo-random words for structured systems.
fn words(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// A sparse system with a dominant diagonal, hence nonsingular.
fn diagonally_dominant(unknowns: usize, seed: u64) -> (Rows<i64>, Vec<BigInt>) {
    let mut next = words(seed);
    let span = u64::try_from(unknowns).unwrap();
    let rows = (0..unknowns)
        .map(|index| {
            let mut row = vec![(index, 1_000 + i64::try_from(next() % 97).unwrap())];
            for _ in 0..3 {
                let column = usize::try_from(next() % span).unwrap();
                if row.iter().all(|&(used, _)| used != column) {
                    row.push((column, i64::try_from(next() % 199).unwrap() - 99));
                }
            }
            row
        })
        .collect();
    let constants = (0..unknowns)
        .map(|_| BigInt::from(next() % 10_000) - 5_000)
        .collect();
    (rows, constants)
}

#[test]
fn an_empty_system_is_rejected() {
    let error = SquareSystem::<i64>::new(0, &[], &[]).unwrap_err();
    assert_eq!(error, Error::Empty);
}

#[test]
fn row_and_constant_counts_must_match_the_unknowns() {
    let rows = sparse(&[&[1, 2]]);
    assert_eq!(
        SquareSystem::new(2, &rows, &big(&[1])).unwrap_err(),
        Error::NotSquare {
            unknowns: 2,
            rows: 1
        }
    );
    let rows = sparse(&[&[1, 2], &[3, 4]]);
    assert_eq!(
        SquareSystem::new(2, &rows, &big(&[1])).unwrap_err(),
        Error::ConstantCount {
            unknowns: 2,
            constants: 1
        }
    );
    let error = system(&rows, &big(&[1, 2]))
        .solve_pair(&big(&[1, 2, 3]), Options::new())
        .unwrap_err();
    assert_eq!(
        error,
        Error::ConstantCount {
            unknowns: 2,
            constants: 3
        }
    );
}

#[test]
fn a_column_past_the_last_unknown_is_rejected() {
    let rows = vec![vec![(0, 1)], vec![(2, 1)]];
    assert_eq!(
        SquareSystem::new(2, &rows, &big(&[1, 1])).unwrap_err(),
        Error::ColumnOutOfRange { row: 1, column: 2 }
    );
}

#[test]
fn a_repeated_column_is_rejected_even_with_a_zero_coefficient() {
    let rows = vec![vec![(0, 1)], vec![(1, 0), (0, 3), (1, 5)]];
    assert_eq!(
        SquareSystem::new(2, &rows, &big(&[1, 1])).unwrap_err(),
        Error::DuplicateEntry { row: 1, column: 1 }
    );
}

#[test]
fn errors_name_the_offending_position() {
    let error = Error::DuplicateEntry { row: 4, column: 7 };
    assert_eq!(error.to_string(), "row 4 repeats column 7");
}

#[test]
fn entry_order_and_explicit_zeros_do_not_matter() {
    let shuffled = vec![vec![(1, 1), (0, 2)], vec![(1, 3), (0, 0)]];
    let sorted = vec![vec![(0, 2), (1, 1)], vec![(1, 3)]];
    let constants = big(&[5, 6]);
    for options in [dixon, markowitz] {
        let first = system(&shuffled, &constants).solve(options()).unwrap();
        let second = system(&sorted, &constants).solve(options()).unwrap();
        assert_eq!(first.solution, vec![ratio(3, 2), ratio(2, 1)]);
        assert_eq!(first, second);
    }
}

#[test]
fn both_methods_agree_on_sparse_systems() {
    for unknowns in [1, 2, 7, 30, 90] {
        let (rows, constants) = diagonally_dominant(unknowns, 0x9E37_79B9);
        let system = system(&rows, &constants);
        let lifted = system.solve_scaled(dixon()).unwrap();
        let eliminated = system.solve_scaled(markowitz()).unwrap();
        assert_eq!(lifted.markowitz_ops, 0);
        assert_eq!(lifted.solution, eliminated.solution);
        assert_integers_solve(&rows, &constants, &lifted.solution);
    }
}

/// Hilbert matrices are the standard dense, badly conditioned example with rational entries.
#[test]
fn both_methods_solve_hilbert_systems() {
    for size in [3_i128, 8, 14] {
        let rows: Rows<Rational> = (0..size)
            .map(|row| {
                (0..size)
                    .map(|column| ratio(1, row + column + 1))
                    .enumerate()
                    .collect()
            })
            .collect();
        let constants: Vec<Rational> = (0..size).map(|row| ratio(row - 2, 7 + row)).collect();
        let system = system(&rows, &constants);
        let lifted = system.solve(dixon()).unwrap();
        assert_solves(&rows, &constants, &lifted.solution);
        let eliminated = system.solve(markowitz()).unwrap();
        assert_eq!(lifted.solution, eliminated.solution);
        assert!(eliminated.markowitz_ops > 0);
    }
}

/// A determinant of one that is a difference of products near `2^124`.
#[test]
fn near_cancellation_keeps_the_exact_solution() {
    let step = 1_i64 << 61;
    let rows = vec![
        vec![(0, step + 1), (1, step)],
        vec![(0, step), (1, step - 1)],
    ];
    let constants = big(&[1, -1]);
    for options in [dixon, markowitz] {
        let solved = system(&rows, &constants).solve_scaled(options()).unwrap();
        assert_integers_solve(&rows, &constants, &solved.solution);
        assert_eq!(*solved.solution.denominator(), BigInt::from(1));
    }
}

#[test]
fn singular_systems_are_reported_whether_or_not_they_are_consistent() {
    let dependent = sparse(&[&[1, 2, 3], &[4, 5, 6], &[5, 7, 9]]);
    let zero_row = vec![vec![(0, 1), (1, 1)], vec![]];
    let zero_column = vec![vec![(0, 1)], vec![(0, 2)]];
    for options in [Options::new, markowitz] {
        for constants in [[1, 2, 3], [1, 2, 4]] {
            let system = system(&dependent, &big(&constants));
            assert_eq!(system.solve(options()).unwrap_err(), Error::Singular);
        }
        for rows in [&zero_row, &zero_column] {
            let system = system(rows, &big(&[1, 0]));
            assert_eq!(system.solve(options()).unwrap_err(), Error::Singular);
        }
    }
}

#[test]
fn a_determinant_divisible_by_the_first_prime_uses_the_second() {
    assert_eq!(u64::try_from(FIRST_PRIME), Ok(Mersenne61::MODULUS));
    let rows = vec![vec![(0, FIRST_PRIME)], vec![(0, 1), (1, 1)]];
    let constants = big(&[3, 2]);
    let solved = system(&rows, &constants).solve(dixon()).unwrap();
    assert_eq!(solved.markowitz_ops, 0);
    let prime = i128::from(FIRST_PRIME);
    assert_eq!(
        solved.solution,
        vec![ratio(3, prime), ratio(2 * prime - 3, prime)]
    );
}

#[test]
fn a_determinant_divisible_by_both_primes_falls_back_to_elimination() {
    let rows = vec![vec![(0, FIRST_PRIME)], vec![(0, 1), (1, SECOND_PRIME)]];
    let constants = big(&[3, 2]);
    let system = system(&rows, &constants);
    assert_eq!(
        system.solve_scaled(dixon()).unwrap_err(),
        Error::LimitReached
    );
    let solved = system.solve_scaled(Options::new()).unwrap();
    assert!(solved.markowitz_ops > 0);
    assert_integers_solve(&rows, &constants, &solved.solution);

    let dual = big(&[5, 7]);
    let pair = system.solve_pair(&dual, Options::new()).unwrap();
    assert!(pair.markowitz_ops > 0);
    assert_eq!(pair.solution.primal, solved.solution);
    assert_integers_solve(&transpose(&rows), &dual, &pair.solution.dual);
}

#[test]
fn bounded_solves_lift_only_when_asked() {
    let (rows, constants) = diagonally_dominant(5, 3);
    let system = system(&rows, &constants);
    let bounded = Options::new().with_limit(Limit::Steps(0));
    assert_eq!(system.solve(bounded).unwrap_err(), Error::LimitReached);
    assert_eq!(system.solve(dixon()).unwrap().markowitz_ops, 0);
    assert_eq!(system.solve(Options::new()).unwrap().markowitz_ops, 0);
}

#[test]
fn the_step_limit_is_exact() {
    let (rows, constants) = diagonally_dominant(12, 5);
    let system = system(&rows, &constants);
    let full = system.solve(markowitz()).unwrap();
    let at = |steps| system.solve(Options::new().with_limit(Limit::Steps(steps)));
    assert_eq!(at(full.markowitz_ops), Ok(full.clone()));
    assert_eq!(at(full.markowitz_ops - 1), Err(Error::LimitReached));
}

#[test]
fn a_pair_shares_one_limit() {
    let (rows, constants) = diagonally_dominant(12, 5);
    let system = system(&rows, &constants);
    let full = system.solve_pair(&constants, markowitz()).unwrap();
    let at = |steps| {
        let options = Options::new().with_limit(Limit::Steps(steps));
        system.solve_pair(&constants, options)
    };
    assert_eq!(at(full.markowitz_ops), Ok(full.clone()));
    assert_eq!(at(full.markowitz_ops - 1), Err(Error::LimitReached));
}

#[test]
fn a_raised_flag_cancels_before_any_work() {
    let (rows, constants) = diagonally_dominant(4, 1);
    let system = system(&rows, &constants);
    let flag = AtomicBool::new(true);
    let mut work = 0;
    for limit in [Limit::Unlimited, Limit::Steps(u64::MAX)] {
        let mut count = |ops| work += ops;
        let options = Options::new()
            .with_limit(limit)
            .with_cancel(&flag)
            .with_work_counter(&mut count);
        assert_eq!(system.solve(options).unwrap_err(), Error::Cancelled);
    }
    let options = Options::new().with_cancel(&flag);
    let error = system.solve_pair(&constants, options).unwrap_err();
    assert_eq!(error, Error::Cancelled);
    assert_eq!(work, 0);
}

/// Raises the flag from the work counter at every point the solver reports.
#[test]
fn a_flag_raised_midway_cancels_at_the_next_report() {
    let (rows, constants) = diagonally_dominant(6, 1);
    let system = system(&rows, &constants);
    for limit in [Limit::Unlimited, Limit::Steps(u64::MAX)] {
        let mut reports = 0;
        let mut count = |_| reports += 1;
        let options = Options::new().with_limit(limit);
        system.solve(options.with_work_counter(&mut count)).unwrap();
        assert!(reports > 2);
        for stop in 1..reports {
            let flag = AtomicBool::new(false);
            let mut seen = 0;
            let mut count = |_| {
                seen += 1;
                flag.store(seen >= stop, Ordering::Relaxed);
            };
            let options = Options::new()
                .with_limit(limit)
                .with_cancel(&flag)
                .with_work_counter(&mut count);
            assert_eq!(system.solve(options).unwrap_err(), Error::Cancelled);
            assert_eq!(seen, stop);
        }
    }
}

#[test]
fn reported_work_is_deterministic_and_covers_elimination() {
    let (rows, constants) = diagonally_dominant(20, 9);
    let system = system(&rows, &constants);
    let measure = |limit| {
        let mut work = 0;
        let mut count = |ops| work += ops;
        let options = Options::new().with_limit(limit);
        let solved = system.solve(options.with_work_counter(&mut count)).unwrap();
        (solved.markowitz_ops, work)
    };
    let (ops, lifted) = measure(Limit::Unlimited);
    assert_eq!(ops, 0);
    assert!(lifted > 0);
    assert_eq!(measure(Limit::Unlimited), (0, lifted));
    let (ops, eliminated) = measure(Limit::Steps(u64::MAX));
    assert!(ops > 0 && eliminated >= ops);
    assert_eq!(measure(Limit::Steps(u64::MAX)), (ops, eliminated));
}

#[test]
fn work_budget_tracks_and_caps_operations() {
    use super::WorkCounter;

    let (rows, constants) = diagonally_dominant(20, 9);
    let system = system(&rows, &constants);
    let mut counter = WorkCounter::new();
    let solved = system
        .solve(Options::new().with_work_budget(&mut counter))
        .unwrap();
    let _ = solved;
    let total = counter.ops();
    assert!(total > 2);
    assert!(!counter.limit_reached());

    let mut capped = WorkCounter::with_limit(total / 2);
    let err = system
        .solve(Options::new().with_work_budget(&mut capped))
        .unwrap_err();
    assert_eq!(err, Error::LimitReached);
    assert!(capped.limit_reached());
    assert!(capped.ops() >= total / 2);
}

#[test]
fn pairs_solve_the_matrix_and_its_transpose() {
    for unknowns in [1, 6, 40] {
        let (rows, constants) = diagonally_dominant(unknowns, 11);
        let dual: Vec<BigInt> = constants.iter().rev().map(|value| value * 3 + 1).collect();
        let system = system(&rows, &constants);
        let lifted = system.solve_pair(&dual, dixon()).unwrap();
        assert_eq!(lifted.markowitz_ops, 0);
        assert_integers_solve(&rows, &constants, &lifted.solution.primal);
        assert_integers_solve(&transpose(&rows), &dual, &lifted.solution.dual);
        let eliminated = system.solve_pair(&dual, markowitz()).unwrap();
        assert_eq!(lifted.solution, eliminated.solution);
    }
}

/// The transpose needs a much larger denominator than the primal solution hints at.
#[test]
fn a_pair_with_unrelated_denominators_is_exact() {
    let rows: Rows<i64> = (0..24)
        .map(|index| vec![(index, i64::MAX - 2 * i64::try_from(index).unwrap())])
        .collect();
    let mut constants = vec![BigInt::ZERO; 24];
    *constants.first_mut().unwrap() = BigInt::from(1);
    let dual = vec![BigInt::from(1); 24];
    let system = system(&rows, &constants);
    let pair = system.solve_pair(&dual, dixon()).unwrap().solution;
    assert_integers_solve(&rows, &constants, &pair.primal);
    assert_integers_solve(&rows, &dual, &pair.dual);
    let swapped = SquareSystem::new(24, &rows, &dual).unwrap();
    let swapped = swapped.solve_pair(&constants, dixon()).unwrap().solution;
    assert_eq!((swapped.primal, swapped.dual), (pair.dual, pair.primal));
}

#[test]
fn coefficients_and_constants_beyond_double_words_are_exact() {
    let huge = BigInt::from(7).pow(150);
    let rows = vec![
        vec![(0, huge.clone()), (1, BigInt::from(-3))],
        vec![(0, BigInt::from(5)), (1, &huge + 1)],
    ];
    let constants = vec![&huge * &huge, BigInt::from(-1)];
    let system = system(&rows, &constants);
    let lifted = system.solve(dixon()).unwrap();
    let as_rationals: Rows<Rational> = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|(at, value)| (*at, value.clone().into()))
                .collect()
        })
        .collect();
    let constants: Vec<Rational> = constants.into_iter().map(Rational::from).collect();
    assert_solves(&as_rationals, &constants, &lifted.solution);
    assert_eq!(lifted.solution, system.solve(markowitz()).unwrap().solution);
}

#[test]
fn extreme_words_do_not_overflow() {
    let rows = sparse(&[
        &[i64::MIN, i64::MAX, i64::MIN],
        &[i64::MAX, i64::MAX, 1],
        &[i64::MIN, 0, i64::MAX],
    ]);
    let constants = vec![
        BigInt::from(i128::MIN),
        BigInt::from(i128::MAX),
        BigInt::from(i64::MIN),
    ];
    for options in [dixon, markowitz] {
        let solved = system(&rows, &constants).solve_scaled(options()).unwrap();
        assert_integers_solve(&rows, &constants, &solved.solution);
    }
}

/// Integer, negative, and zero solutions leave the lifting loop through different exits.
#[test]
fn integral_and_zero_solutions_have_denominator_one() {
    let rows = sparse(&[&[2, 1], &[1, 1]]);
    for constants in [[0, 0], [5, 3], [-5, -3]] {
        let constants = big(&constants);
        let solved = system(&rows, &constants).solve_scaled(dixon()).unwrap();
        assert_eq!(*solved.solution.denominator(), BigInt::from(1));
        assert_integers_solve(&rows, &constants, &solved.solution);
    }
    let large = vec![BigInt::from(3).pow(400), BigInt::from(1)];
    let solved = system(&rows, &large).solve_scaled(dixon()).unwrap();
    assert_integers_solve(&rows, &large, &solved.solution);
}

#[test]
fn a_scaled_solution_splits_into_its_parts() {
    let rows = sparse(&[&[2, 0], &[0, 3]]);
    let solved = system(&rows, &big(&[1, 1])).solve_scaled(dixon()).unwrap();
    assert_eq!(solved.solution.numerators(), big(&[3, 2]));
    let (numerators, denominator) = solved.solution.into_parts();
    assert_eq!((numerators, denominator), (big(&[3, 2]), BigInt::from(6)));
}

fn any_rows(value: impl Strategy<Value = i64> + Clone) -> impl Strategy<Value = Rows<i64>> {
    (1_usize..6)
        .prop_flat_map(move |size| {
            let row = prop::collection::vec(value.clone(), size);
            prop::collection::vec(row, size)
        })
        .prop_map(|rows| {
            rows.into_iter()
                .map(|row| row.into_iter().enumerate().collect())
                .collect()
        })
}

fn any_entry() -> impl Strategy<Value = i64> + Clone {
    prop_oneof![
        4 => Just(0),
        4 => -4_i64..5,
        1 => any::<i64>(),
        1 => Just(FIRST_PRIME),
        1 => Just(SECOND_PRIME),
    ]
}

proptest! {
    #[test]
    fn methods_agree_on_any_system(
        rows in any_rows(any_entry()),
        constants in prop::collection::vec(any::<i64>(), 6),
    ) {
        let constants: Vec<BigInt> =
            constants.into_iter().take(rows.len()).map(BigInt::from).collect();
        let system = system(&rows, &constants);
        let default = system.solve_scaled(Options::new());
        let eliminated = system.solve_scaled(markowitz());
        prop_assert_eq!(
            default.as_ref().map(|solved| &solved.solution),
            eliminated.as_ref().map(|solved| &solved.solution)
        );
        if let Ok(solved) = default {
            assert_integers_solve(&rows, &constants, &solved.solution);
        }
    }

    #[test]
    fn rational_rows_solve_exactly(
        rows in any_rows(-9_i64..10),
        scales in prop::collection::vec(1_i128..60, 6),
    ) {
        let scaled: Rows<Rational> = rows
            .iter()
            .zip(&scales)
            .map(|(row, &scale)| {
                row.iter()
                    .map(|&(at, value)| (at, ratio(i128::from(value), scale)))
                    .collect()
            })
            .collect();
        let constants: Vec<Rational> =
            scales.iter().take(rows.len()).map(|&scale| ratio(scale - 30, 11)).collect();
        match system(&scaled, &constants).solve(Options::new()) {
            Ok(solved) => assert_solves(&scaled, &constants, &solved.solution),
            Err(error) => prop_assert_eq!(error, Error::Singular),
        }
    }
}

#[test]
fn rational_rhs_clearing_solves_single_and_pair_exactly() {
    let rows = sparse(&[&[2, 1], &[0, 3]]);
    let rat_rows: Rows<Rational> = rows
        .iter()
        .map(|row| row.iter().map(|&(c, v)| (c, v.into())).collect())
        .collect();
    let primal_rhs = [ratio(5, 6), ratio(2, 5)];
    let dual_rhs = [ratio(1, 3), ratio(-7, 4)];

    let (sys, denom) = SquareSystem::<i64>::from_rational_rhs(2, &rows, &primal_rhs).unwrap();
    assert_eq!(denom, BigInt::from(30));
    let scaled = sys.solve_scaled(Options::new()).unwrap();
    let unscaled = scaled.solution.to_rationals_div(&denom).unwrap();
    assert_solves(&rat_rows, &primal_rhs, &unscaled);
    assert_eq!(
        scaled.solution.to_rationals_div(&BigInt::ZERO),
        Err(crate::rational::Error::ZeroDenominator)
    );

    let single =
        SquareSystem::<i64>::solve_with_rational_rhs(2, &rows, &primal_rhs, Options::new())
            .unwrap();
    assert_eq!(single.solution, unscaled);

    let pair = SquareSystem::<i64>::solve_pair_with_rational_rhs(
        2,
        &rows,
        &primal_rhs,
        &dual_rhs,
        Options::new(),
    )
    .unwrap();
    assert_solves(&rat_rows, &primal_rhs, &pair.solution.primal);
    let rat_t: Rows<Rational> = transpose(&rows)
        .iter()
        .map(|row| row.iter().map(|&(c, v)| (c, v.into())).collect())
        .collect();
    assert_solves(&rat_t, &dual_rhs, &pair.solution.dual);
}
