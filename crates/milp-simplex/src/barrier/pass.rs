//! Products of a sparse matrix and its transpose with dense vectors, in one pass where both are
//! wanted.
//!
//! The matrix of a large model does not fit in the cache next to its factor, so reading it once
//! costs less than reading it by column and then by row. Every row still adds up its entries in
//! ascending column order, as it does on its own, so the products are the same to the bit.

use milp_core::index;

use super::coord::ColIdx;
use super::{kernel, lanes};
use crate::{session, sparse};

const SITE: &&str = &"barrier::pass";

/// One column of the matrix, over rows numbered by `I`.
#[derive(Clone, Copy)]
pub(super) struct Line<'a, I> {
    index: &'a [I],
    values: &'a [f64],
}

impl<'a, I: index::Key> Line<'a, I> {
    fn new(
        by_column: &'a sparse::Lines<I, f64>,
        column: ColIdx,
    ) -> Result<Line<'a, I>, session::InvariantError> {
        let (index, values) = by_column
            .line_slices(column.get())
            .ok_or(session::InvariantError { at: SITE })?;

        Ok(Line { index, values })
    }

    /// The column's entry of `Aᵀy`.
    #[inline]
    pub(super) fn lift<const N: usize>(
        self,
        y: &[lanes::Lanes<N>],
    ) -> Result<lanes::Lanes<N>, session::InvariantError> {
        let mut total = [0.0; N];
        for (row, &value) in self.index.iter().zip(self.values) {
            let entry = kernel::at(y, row.slot(), SITE)?;
            total = lanes::plus(total, lanes::scaled(entry, value));
        }
        Ok(total)
    }

    // Adds the column's share of `A x` to `rows`.
    #[inline]
    fn spread<const N: usize>(
        self,
        x: lanes::Lanes<N>,
        rows: &mut [lanes::Lanes<N>],
    ) -> Result<(), session::InvariantError> {
        for (row, &value) in self.index.iter().zip(self.values) {
            let into = kernel::at_mut(rows, row.slot(), SITE)?;
            *into = lanes::plus(*into, lanes::scaled(x, value));
        }
        Ok(())
    }
}

/// Adds `A x` to `rows`, with the entry of `x` for each column being what `value_of` makes of the
/// column's number, the column itself and its entry of `Aᵀy`.
pub(super) fn through<I: index::Key, const N: usize>(
    by_column: &sparse::Lines<I, f64>,
    y: &[lanes::Lanes<N>],
    rows: &mut [lanes::Lanes<N>],
    mut value_of: impl FnMut(
        ColIdx,
        Line<'_, I>,
        lanes::Lanes<N>,
    ) -> Result<lanes::Lanes<N>, session::InvariantError>,
) -> Result<(), session::InvariantError> {
    for column in ColIdx::all().take(by_column.count() as usize) {
        let line = Line::new(by_column, column)?;
        let x = value_of(column, line, line.lift(y)?)?;
        line.spread(x, rows)?;
    }
    Ok(())
}

/// `A x` for the entry of `x` that `value_of` gives for each column.
pub(super) fn product<I: index::Key, const N: usize>(
    by_column: &sparse::Lines<I, f64>,
    equations: usize,
    value_of: impl Fn(ColIdx) -> Result<lanes::Lanes<N>, session::InvariantError>,
) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
    let mut rows = vec![[0.0; N]; equations];
    for column in ColIdx::all().take(by_column.count() as usize) {
        Line::new(by_column, column)?.spread(value_of(column)?, &mut rows)?;
    }
    Ok(rows)
}

/// What [`product`] gives, and the part of it from the columns `part_of` tells to be in it.
pub(super) fn split<I: index::Key, const N: usize>(
    by_column: &sparse::Lines<I, f64>,
    equations: usize,
    value_of: impl Fn(ColIdx) -> Result<lanes::Lanes<N>, session::InvariantError>,
    part_of: impl Fn(ColIdx) -> bool,
) -> Result<[Vec<lanes::Lanes<N>>; 2], session::InvariantError> {
    let mut whole = vec![[0.0; N]; equations];
    let mut part = whole.clone();
    for column in ColIdx::all().take(by_column.count() as usize) {
        let line = Line::new(by_column, column)?;
        let x = value_of(column)?;
        line.spread(x, &mut whole)?;
        if part_of(column) {
            line.spread(x, &mut part)?;
        }
    }
    Ok([whole, part])
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::{kernel, pass, problem};
    use crate::sparse;

    // Entries whose sums depend on the order they are taken in, and columns without any.
    fn matrix(rows: u32, columns: u32) -> sparse::Lines<EqIdx, f64> {
        sparse::Lines::from_lines((0..columns).map(|column| {
            (0..rows)
                .filter(move |row| (row * 7 + column * 5) % 11 < column % 5)
                .map(move |row| {
                    let value = f64::from((row * 31 + column * 17) % 23) / 7.0 - 1.4;
                    (EqIdx::from_slot(row), value)
                })
        }))
    }

    fn vector(length: u32, seed: u32) -> Vec<f64> {
        (0..length)
            .map(|at| f64::from((at * 13 + seed) % 29) / 3.0 - 4.7)
            .collect()
    }

    #[test]
    fn a_shared_pass_gives_the_products_of_separate_ones_to_the_bit() {
        for (rows, columns) in [(0, 0), (1, 3), (13, 40), (60, 25)] {
            let by_column = matrix(rows, columns);
            let by_row = by_column.transposed::<ColIdx>(rows);
            let (x, y) = (vector(columns, 1), vector(rows, 2));
            let even: Vec<f64> = (0..)
                .zip(&x)
                .map(|(at, &x)| if at % 2 == 0 { x } else { 0.0 })
                .collect();
            let product = problem::gather(&by_row, &x).unwrap();
            let part = problem::gather(&by_row, &even).unwrap();
            let known = problem::gather(&by_column, &y).unwrap();

            let mut lifted = Vec::new();
            let mut through = vec![[0.0]; rows as usize];
            pass::through(
                &by_column,
                y.as_chunks::<1>().0,
                &mut through,
                |at, line, [own]| {
                    assert_eq!(line.lift(y.as_chunks::<1>().0), Ok([own]));
                    lifted.push(own);
                    kernel::at(&x, at.slot(), &"x").map(|x| [x])
                },
            )
            .unwrap();
            let value_of = |at: ColIdx| kernel::at(&x, at.slot(), &"x").map(|x| [x]);
            let equations = rows as usize;
            let alone = pass::product(&by_column, equations, value_of).unwrap();
            let [whole, half] =
                pass::split(&by_column, equations, value_of, |at| at.get() % 2 == 0).unwrap();

            assert_eq!(lifted, known);
            assert_eq!(through.as_flattened(), product);
            assert_eq!(alone.as_flattened(), product);
            assert_eq!(whole.as_flattened(), product);
            assert_eq!(half.as_flattened(), part);
        }
    }

    #[test]
    fn a_vector_too_short_for_the_matrix_is_refused() {
        let by_column = matrix(13, 40);
        let mut rows = vec![[0.0]; 13];

        assert!(pass::through(&by_column, &[[1.0]; 5], &mut rows, |_, _, own| Ok(own)).is_err());
        assert!(pass::product(&by_column, 5, |_| Ok([1.0])).is_err());
    }
}
