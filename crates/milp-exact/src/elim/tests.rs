//! Unit tests for peer-indexed sparse Markowitz elimination.

use super::{ColIdx, Error, Options, RowIdx, Tableau, solve_sparse};
use crate::algebra::ExactScalar;
use crate::value::Value;

fn sparse_value(rows: &[Vec<(usize, i64)>]) -> Vec<Vec<(ColIdx, Value)>> {
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|&(col, val)| (ColIdx::new(col), Value::from_i64(val)))
                .collect()
        })
        .collect()
}

fn rhs_value(values: &[i64]) -> Vec<Value> {
    values.iter().map(|&v| Value::from_i64(v)).collect()
}

fn verify_solution<T: ExactScalar>(rows: &[Vec<(ColIdx, T)>], rhs: &[T], sol: &[T]) {
    assert_eq!(sol.len(), rows.len());
    for (row, target) in rows.iter().zip(rhs) {
        let mut acc = T::zero();
        for (col, coeff) in row {
            let term = coeff.checked_mul(sol.get(col.get()).unwrap()).unwrap();
            acc = acc.checked_add(&term).unwrap();
        }
        assert_eq!(&acc, target);
    }
}

#[test]
fn rejects_invalid_shapes_and_indices() {
    assert_eq!(
        solve_sparse::<Value>(&[], &[], Options::default(), |_| true),
        Err(Error::Empty)
    );
    let one = sparse_value(&[vec![(0, 1)]]);
    assert_eq!(
        solve_sparse(&one, &[], Options::default(), |_| true),
        Err(Error::RhsLengthMismatch {
            expected: 1,
            actual: 0,
        })
    );
    let bad_col = sparse_value(&[vec![(1, 1)]]);
    assert_eq!(
        solve_sparse(&bad_col, &rhs_value(&[1]), Options::default(), |_| true),
        Err(Error::ColOutOfRange {
            row: RowIdx::new(0),
            col: ColIdx::new(1),
        })
    );
    let dup = sparse_value(&[vec![(0, 1), (0, 2)]]);
    assert_eq!(
        solve_sparse(&dup, &rhs_value(&[1]), Options::default(), |_| true),
        Err(Error::DuplicateCol {
            row: RowIdx::new(0),
            col: ColIdx::new(0),
        })
    );
}

#[test]
fn row_singleton_fast_path_solves_triangular_system() {
    let rows = sparse_value(&[
        vec![(0, 2), (1, 1), (2, -1)],
        vec![(1, 3), (2, 1)],
        vec![(2, 4)],
    ]);
    let rhs = rhs_value(&[3, 5, 8]);
    let out = solve_sparse(&rows, &rhs, Options::default(), |_| true).unwrap();
    assert_eq!(out.singleton_pivots, 3);
    assert_eq!(out.net_fill, 0);
    verify_solution(&rows, &rhs, &out.values);
}

#[test]
fn col_singleton_fast_path_solves_upper_structure() {
    // No row singletons initially; column 0 is a singleton in row 0.
    let rows = sparse_value(&[
        vec![(0, 1), (1, 2), (2, 3)],
        vec![(1, 1), (2, 1)],
        vec![(1, 2), (2, 5)],
    ]);
    let rhs = rhs_value(&[14, 5, 16]);
    let out = solve_sparse(&rows, &rhs, Options::default(), |_| true).unwrap();
    assert!(out.singleton_pivots >= 1);
    verify_solution(&rows, &rhs, &out.values);
}

#[test]
fn detects_structural_and_numerical_singularity() {
    let zero_row = sparse_value(&[vec![(0, 1)], vec![]]);
    assert_eq!(
        solve_sparse(&zero_row, &rhs_value(&[1, 0]), Options::default(), |_| true),
        Err(Error::Singular)
    );
    let zero_col = sparse_value(&[vec![(0, 1)], vec![(0, 2)]]);
    assert_eq!(
        solve_sparse(&zero_col, &rhs_value(&[1, 2]), Options::default(), |_| true),
        Err(Error::Singular)
    );
    let dependent = sparse_value(&[
        vec![(0, 1), (1, 2), (2, 3)],
        vec![(0, 4), (1, 5), (2, 6)],
        vec![(0, 7), (1, 8), (2, 9)],
    ]);
    assert_eq!(
        solve_sparse(
            &dependent,
            &rhs_value(&[1, 2, 3]),
            Options::default(),
            |_| true
        ),
        Err(Error::Singular)
    );
}

#[test]
fn markowitz_pivoting_solves_dense_small_systems() {
    // 4x4 system with no initial singletons (exercises general Markowitz path and cancellation).
    let rows = sparse_value(&[
        vec![(0, 2), (1, 1), (2, 1), (3, 1)],
        vec![(0, 1), (1, 3), (2, 2), (3, 1)],
        vec![(0, 1), (1, 2), (2, 4), (3, 2)],
        vec![(0, 1), (1, 1), (2, 2), (3, 5)],
    ]);
    let rhs = rhs_value(&[10, 15, 22, 26]);
    let out = solve_sparse(&rows, &rhs, Options::default(), |_| true).unwrap();
    assert!(out.ops > 0);
    verify_solution(&rows, &rhs, &out.values);

    // Non-symmetric 4x4 system with exact cancellation during elimination.
    let cancel_rows = sparse_value(&[
        vec![(0, 1), (1, 2), (2, 0), (3, 1)],
        vec![(0, 1), (1, 2), (2, 3), (3, 1)],
        vec![(0, 2), (1, 1), (2, 1), (3, 3)],
        vec![(0, 0), (1, 1), (2, 2), (3, 1)],
    ]);
    let cancel_rhs = rhs_value(&[4, 10, 15, 8]);
    let cancel_out = solve_sparse(&cancel_rows, &cancel_rhs, Options::default(), |_| true).unwrap();
    verify_solution(&cancel_rows, &cancel_rhs, &cancel_out.values);
}

#[test]
fn cancellation_and_fill_limit_are_accounted_accurately() {
    // 4x4 cyclic matrix (diagonally dominant, nonzero determinant) that creates fill during elimination.
    let rows = sparse_value(&[
        vec![(0, 3), (1, 1), (3, 1)],
        vec![(0, 1), (1, 3), (2, 1)],
        vec![(1, 1), (2, 3), (3, 1)],
        vec![(0, 1), (2, 1), (3, 3)],
    ]);
    let rhs = rhs_value(&[1, 2, 3, 4]);
    let err = solve_sparse(
        &rows,
        &rhs,
        Options {
            max_fill: Some(0),
            search_limit: 8,
        },
        |_| true,
    )
    .unwrap_err();
    assert!(matches!(err, Error::FillLimitExceeded { limit: 0, .. }));

    let unlimited = solve_sparse(&rows, &rhs, Options::default(), |_| true).unwrap();
    assert!(unlimited.net_fill > 0);
    verify_solution(&rows, &rhs, &unlimited.values);

    // 4x4 matrix where row 1 minus row 0 cancels an existing off-diagonal entry (col 1).
    let cancel_rows = sparse_value(&[
        vec![(0, 1), (1, 2), (2, 1)],
        vec![(0, 1), (1, 2), (2, 3), (3, 1)],
        vec![(1, 1), (2, 1), (3, 2)],
        vec![(0, 2), (2, 1), (3, 1)],
    ]);
    let cancel_rhs = rhs_value(&[4, 10, 9, 8]);
    let cancel_out = solve_sparse(&cancel_rows, &cancel_rhs, Options::default(), |_| true).unwrap();
    verify_solution(&cancel_rows, &cancel_rhs, &cancel_out.values);
}

#[test]
fn op_callback_stops_deterministically() {
    let rows = sparse_value(&[
        vec![(0, 2), (1, 1), (2, 1)],
        vec![(0, 1), (1, 3), (2, 1)],
        vec![(0, 1), (1, 1), (2, 4)],
    ]);
    let rhs = rhs_value(&[1, 2, 3]);
    let mut seen_a = Vec::new();
    let res_a = solve_sparse(&rows, &rhs, Options::default(), |cost| {
        seen_a.push(cost);
        seen_a.len() < 3
    });
    let mut seen_b = Vec::new();
    let res_b = solve_sparse(&rows, &rhs, Options::default(), |cost| {
        seen_b.push(cost);
        seen_b.len() < 3
    });
    assert_eq!(res_a, Err(Error::Stopped));
    assert_eq!(res_b, Err(Error::Stopped));
    assert_eq!(seen_a, seen_b);
}

#[test]
fn op_callback_stops_in_from_sparse_select_pivot_and_isolated_singleton() {
    let rows = sparse_value(&[
        vec![(0, 2), (1, 1), (2, 1)],
        vec![(0, 1), (1, 3), (2, 1)],
        vec![(0, 1), (1, 1), (2, 4)],
    ]);
    let rhs = rhs_value(&[1, 2, 3]);

    let mut build_calls = 0_usize;
    let early_build = Tableau::from_sparse(&rows, &rhs, &mut |_| {
        build_calls += 1;
        build_calls < 2
    });
    assert!(matches!(early_build, Err(Error::Stopped)));
    assert_eq!(build_calls, 2);

    let mut tableau = Tableau::from_sparse(&rows, &rhs, &mut |_| true).unwrap();
    let mut pivot_calls = 0_usize;
    let early_pivot = tableau.select_pivot(8, &mut |_| {
        pivot_calls += 1;
        false
    });
    assert!(matches!(early_pivot, Err(Error::Stopped)));
    assert_eq!(pivot_calls, 1);

    // Isolated 1x1 row singleton must charge `on_op` even without dependent rows.
    let diag = sparse_value(&[vec![(0, 3)]]);
    let diag_rhs = rhs_value(&[9]);
    let mut diag_tableau = Tableau::from_sparse(&diag, &diag_rhs, &mut |_| true).unwrap();
    let mut singleton_calls = 0_usize;
    let stopped_singleton = diag_tableau.eliminate_row_singleton(RowIdx::new(0), &mut |_| {
        singleton_calls += 1;
        false
    });
    assert_eq!(stopped_singleton, Err(Error::Stopped));
    assert_eq!(singleton_calls, 1);
}

#[test]
fn wide_min_pivot_returns_overflow_not_singular() {
    use crate::wide::Wide;

    let min = Value::from_integer(Wide::MIN);
    let one = Value::ONE;
    let two = Value::from_i64(2);

    // Row singleton path.
    let row_single = vec![vec![(ColIdx::new(0), min)]];
    assert_eq!(
        solve_sparse(&row_single, &[one], Options::default(), |_| true),
        Err(Error::Overflow)
    );

    // Column singleton path: no row singletons, column 0 appears only in row 0.
    let col_single = vec![
        vec![
            (ColIdx::new(0), min),
            (ColIdx::new(1), one),
            (ColIdx::new(2), one),
        ],
        vec![(ColIdx::new(1), one), (ColIdx::new(2), two)],
        vec![(ColIdx::new(1), two), (ColIdx::new(2), one)],
    ];
    assert_eq!(
        solve_sparse(&col_single, &[one, one, one], Options::default(), |_| true),
        Err(Error::Overflow)
    );

    // General Markowitz path: all degrees are 2, tie-break selects (row 0, col 0).
    let general = vec![
        vec![(ColIdx::new(0), min), (ColIdx::new(1), one)],
        vec![(ColIdx::new(0), one), (ColIdx::new(1), min)],
    ];
    assert_eq!(
        solve_sparse(&general, &[one, one], Options::default(), |_| true),
        Err(Error::Overflow)
    );
}

#[cfg(feature = "bigint")]
#[test]
fn solves_hilbert_matrix_over_arbitrary_precision_rational() {
    use crate::rational::Rational;

    let n = 6_usize;
    let rows: Vec<Vec<(ColIdx, Rational)>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let denom = i128::try_from(i + j + 1).unwrap();
                    (ColIdx::new(j), Rational::new(1, denom).unwrap())
                })
                .collect()
        })
        .collect();
    let exact_x: Vec<Rational> = (1..=n)
        .map(|k| Rational::from(i128::try_from(k).unwrap()))
        .collect();
    let rhs: Vec<Rational> = rows
        .iter()
        .map(|row| {
            row.iter().fold(Rational::ZERO, |acc, (col, coeff)| {
                acc + coeff * exact_x.get(col.get()).unwrap()
            })
        })
        .collect();

    let out = solve_sparse(&rows, &rhs, Options::default(), |_| true).unwrap();
    assert_eq!(out.values, exact_x);
    verify_solution(&rows, &rhs, &out.values);
}
