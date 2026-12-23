//! Differential tests of the peeled basis solve against the whole-matrix exact solver.

use num_traits::{One as _, Signed as _, Zero as _};
use proptest::prelude::*;

use milp_core::clock;
use milp_exact::{dixon, linear};

type Row = Vec<(u32, i64)>;

fn big(values: &[i64]) -> Vec<num_bigint::BigInt> {
    values
        .iter()
        .map(|&v| num_bigint::BigInt::from(v))
        .collect()
}

/// Leading, trailing, and core sizes.
fn shape(rows: &[Row]) -> (usize, usize, usize) {
    let by_row = super::Matrix::from_rows(rows.len(), rows).unwrap();
    let by_col = by_row.transposed().unwrap();
    let border = super::Border::peel(&by_row, &by_col).unwrap();
    assert_eq!(border.core_rows.len(), border.core_cols.len());
    assert_eq!(border.len() + border.core_rows.len(), rows.len());
    (
        border.leading.len(),
        border.trailing.len(),
        border.core_rows.len(),
    )
}

fn peeled(
    rows: &[Row],
    b: &[num_bigint::BigInt],
    c: &[num_bigint::BigInt],
) -> Option<dixon::ScaledPair> {
    super::solve_pair(rows.len(), rows, b, c, linear::Limit::Unlimited, None)
}

fn whole(
    rows: &[Row],
    b: &[num_bigint::BigInt],
    c: &[num_bigint::BigInt],
) -> Option<dixon::ScaledPair> {
    super::lift_pair(rows.len(), rows, b, c, linear::Limit::Unlimited, None)
}

fn assert_same_values(got: &dixon::ScaledSolution, want: &dixon::ScaledSolution) {
    assert!(got.1.is_positive() && want.1.is_positive());
    assert_eq!(got.0.len(), want.0.len());
    for (g, w) in got.0.iter().zip(&want.0) {
        assert_eq!(g * &want.1, w * &got.1);
    }
}

fn assert_solves(rows: &[Row], rhs: &[num_bigint::BigInt], solution: &dixon::ScaledSolution) {
    let (nums, den) = solution;
    for (row, target) in rows.iter().zip(rhs) {
        let lhs: num_bigint::BigInt = row
            .iter()
            .map(|&(col, coeff)| nums.get(col as usize).unwrap() * coeff)
            .sum();
        assert_eq!(lhs, target * den);
    }
}

fn assert_matches_whole(rows: &[Row], b: &[num_bigint::BigInt], c: &[num_bigint::BigInt]) {
    let got = peeled(rows, b, c).expect("peeled solve");
    let want = whole(rows, b, c).expect("whole solve");
    assert_same_values(&got.0, &want.0);
    assert_same_values(&got.1, &want.1);

    assert_solves(rows, b, &got.0);
    assert_solves(&renumbered(rows, |r, col| (col, r)), c, &got.1);
}

/// Moves every entry `(row, col)` to `position(row, col)`.
fn renumbered(rows: &[Row], position: impl Fn(u32, u32) -> (u32, u32)) -> Vec<Row> {
    let mut out = vec![Vec::new(); rows.len()];
    for (r, row) in (0_u32..).zip(rows) {
        for &(col, coeff) in row {
            let (new_row, new_col) = position(r, col);
            out.get_mut(new_row as usize)
                .unwrap()
                .push((new_col, coeff));
        }
    }
    out
}

fn ring(k: u32) -> Vec<Row> {
    (0..k).map(|i| vec![(i, 4), ((i + 1) % k, 1)]).collect()
}

#[test]
fn singleton_chain_solves_without_a_core() {
    // Lower bidiagonal with mixed-sign, non-unit pivots: denominators grow along the chain.
    let rows: Vec<Row> = (0..40_u32)
        .map(|i| {
            let pivot = if i % 2 == 0 { i64::from(i) + 2 } else { -3 };
            if i == 0 {
                vec![(0, pivot)]
            } else {
                vec![(i - 1, 5 - i64::from(i % 11)), (i, pivot)]
            }
        })
        .collect();
    assert_eq!(shape(&rows), (40, 0, 0));
    let b: Vec<i64> = (0..40).map(|i| 7 * i - 100).collect();
    let c: Vec<i64> = (0..40).map(|i| 13 - i * i).collect();
    assert_matches_whole(&rows, &big(&b), &big(&c));
}

#[test]
fn shared_pivot_factors_do_not_inflate_the_denominator() {
    // Ten parallel thirds feed one sum: the common denominator stays 3, not 3^10.
    let mut rows: Vec<Row> = (0..10).map(|i| vec![(i, 3)]).collect();
    rows.push((0..=10).map(|i| (i, 1)).collect());
    let ones = big(&[1; 11]);
    let ((x, x_den), _) = peeled(&rows, &ones, &ones).unwrap();
    assert_eq!(x_den, num_bigint::BigInt::from(3));
    assert_eq!(x.last(), Some(&num_bigint::BigInt::from(3 - 10)));
    assert_matches_whole(&rows, &ones, &ones);
}

#[test]
fn borders_around_several_cyclic_blocks_match_the_whole_solve() {
    // Leading {0, 1}; cyclic blocks {2, 3} and {5, 6, 7} joined through singleton 4, which stays
    // in the core; trailing {8, 9}.
    let rows: Vec<Row> = vec![
        vec![(0, -7)],
        vec![(0, 2), (1, 4)],
        vec![(1, 3), (2, 5), (3, -2)],
        vec![(0, 1), (2, 3), (3, 11)],
        vec![(2, 1), (3, 1), (4, -6)],
        vec![(4, 9), (5, 2), (6, 1)],
        vec![(6, 4), (7, -5)],
        vec![(1, 8), (5, 3), (7, 10)],
        vec![(3, 2), (7, 1), (8, 12)],
        vec![(0, 5), (8, -1), (9, 15)],
    ];
    assert_eq!(shape(&rows), (2, 2, 6));
    let b = big(&[1, -2, 3, -4, 5, -6, 7, -8, 9, -10]);
    let c = big(&[-3, 1, 4, -1, 5, 9, -2, 6, 5, -3]);
    assert_matches_whole(&rows, &b, &c);

    // The same blocks under scrambled row and column numbers.
    let scramble = |i: u32| (i * 7 + 3) % 10;
    let mixed = renumbered(&rows, |r, col| (scramble(r), scramble(col + 1)));
    assert_eq!(shape(&mixed), (2, 2, 6));
    assert_matches_whole(&mixed, &b, &c);
}

#[test]
fn one_cyclic_block_and_thin_borders_keep_the_whole_solve() {
    let rows = ring(9);
    assert_eq!(shape(&rows), (0, 0, 9));
    let rhs = big(&[2, -1, 3, 5, -8, 0, 1, 1, 4]);
    assert!(peeled(&rows, &rhs, &rhs).is_some());
    assert_eq!(peeled(&rows, &rhs, &rhs), whole(&rows, &rhs, &rhs));

    // One border unknown in seventeen falls below the split threshold.
    let mut thin = ring(16);
    thin.push(vec![(0, 1), (16, 3)]);
    assert_eq!(shape(&thin), (0, 1, 16));
    let rhs = big(&[1; 17]);
    assert!(peeled(&thin, &rhs, &rhs).is_some());
    assert_eq!(peeled(&thin, &rhs, &rhs), whole(&thin, &rhs, &rhs));
}

#[test]
fn repeated_entries_and_explicit_zeros_never_become_pivots() {
    // Column 0 of row 0 sums to 5; the zero at (0, 1) is not structural.
    let rows: Vec<Row> = vec![
        vec![(0, 2), (1, 0), (0, 3)],
        vec![(0, 1), (1, 2)],
        vec![(1, 1), (2, 7), (1, 1)],
    ];
    assert_eq!(shape(&rows), (0, 2, 1));
    assert_matches_whole(&rows, &big(&[1, 2, 3]), &big(&[4, 5, 6]));
}

#[test]
fn extreme_coefficients_and_wide_right_hand_sides_stay_exact() {
    let rows: Vec<Row> = vec![
        vec![(0, i64::MIN)],
        vec![(0, i64::MAX), (1, i64::MIN)],
        vec![(0, i64::MIN), (1, i64::MAX), (2, -1)],
    ];
    assert_eq!(shape(&rows), (3, 0, 0));
    let wide: num_bigint::BigInt = (num_bigint::BigInt::one() << 200_u32) + 1_i64;
    let b = [wide.clone(), -&wide, num_bigint::BigInt::zero()];
    let c = [
        wide,
        num_bigint::BigInt::one(),
        num_bigint::BigInt::from(-9),
    ];
    assert_matches_whole(&rows, &b, &c);
}

#[test]
fn singular_malformed_and_cancelled_systems_return_none() {
    let b = big(&[1, 1, 1]);
    // Structurally singular: rows 0 and 1 compete for column 0.
    let structural = [vec![(0, 1)], vec![(0, 2)], vec![(1, 1), (2, 1)]];
    assert_eq!(peeled(&structural, &b, &b), None);
    // Numerically singular core behind a border.
    let numeric = [
        vec![(0, 1), (1, 2)],
        vec![(0, 2), (1, 4)],
        vec![(0, 1), (2, 1)],
    ];
    assert_eq!(shape(&numeric), (0, 1, 2));
    assert_eq!(peeled(&numeric, &b, &b), None);
    // Out-of-range column and short right-hand sides.
    let outside = [vec![(0, 1)], vec![(1, 1)], vec![(3, 1)]];
    assert_eq!(peeled(&outside, &b, &b), None);
    let identity = [vec![(0, 1)], vec![(1, 1)], vec![(2, 1)]];
    assert_eq!(peeled(&identity, &big(&[1, 1]), &b), None);
    assert_eq!(peeled(&identity, &b, &big(&[1, 1])), None);

    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let out = super::solve_pair(
        3,
        &identity,
        &b,
        &b,
        linear::Limit::Unlimited,
        Some(&cancelled),
    );
    assert_eq!(out, None);
}

fn nonzero(limit: i64) -> impl Strategy<Value = i64> {
    (1..=limit, any::<bool>()).prop_map(|(mag, neg)| if neg { -mag } else { mag })
}

/// A scrambled block lower triangular system with diagonal blocks of one to four unknowns.
fn block_triangular() -> impl Strategy<Value = (Vec<Row>, Vec<i64>, Vec<i64>)> {
    let size = prop_oneof![3 => Just(1_u32), 1 => 2..=4_u32];
    prop::collection::vec(size, 1..14).prop_flat_map(|sizes| {
        let k = sizes.iter().sum::<u32>();
        let len = k as usize;
        let order = || Just((0..k).collect::<Vec<u32>>()).prop_shuffle();
        let below = prop::collection::btree_map(0..k, nonzero(99_999), 0..4);
        (
            prop::collection::vec((nonzero(999), below), len),
            (order(), order()),
            prop::collection::vec(-1_000_000_i64..1_000_000, len),
            prop::collection::vec(-1_000_i64..1_000, len),
        )
            .prop_map(move |(lines, (row_of, col_of), b, c)| {
                let places = sizes
                    .iter()
                    .scan(0, |next, &size| {
                        let start = *next;
                        *next += size;
                        Some((start, size))
                    })
                    .flat_map(|(start, size)| (0..size).map(move |i| (start, size, i)));
                let rows: Vec<Row> = places
                    .zip(&lines)
                    .map(|((start, size, i), (pivot, below))| {
                        let mut row = vec![(start + i, *pivot)];
                        if size > 1 {
                            // Closes a cycle whose product exceeds the diagonal's.
                            row.push((start + (i + 1) % size, 1_001));
                        }
                        row.extend(below.range(..start).map(|(&col, &v)| (col, v)));
                        row
                    })
                    .collect();
                let place = |order: &[u32], i: u32| *order.get(i as usize).unwrap();
                let rows = renumbered(&rows, |r, col| (place(&row_of, r), place(&col_of, col)));
                (rows, b, c)
            })
    })
}

proptest! {
    #[test]
    fn scrambled_block_triangular_systems_match_the_whole_solve(
        (rows, b, c) in block_triangular()
    ) {
        assert_matches_whole(&rows, &big(&b), &big(&c));
    }
}
