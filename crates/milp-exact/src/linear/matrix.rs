//! Sparse integer matrices, with word-sized coefficients kept apart from larger ones.

use num_bigint::BigInt;

use super::solution::ScaledSolution;

/// One sparse row. Columns are distinct, coefficients are nonzero, and each list is sorted.
#[derive(Clone, Debug, Default)]
pub struct Row {
    /// Coefficients that fit in a word.
    narrow: Vec<(usize, i64)>,
    /// All others.
    wide: Vec<(usize, BigInt)>,
}

impl Row {
    /// Collects entries with distinct columns, dropping zeros.
    pub(super) fn from_words(terms: impl Iterator<Item = (usize, i64)>) -> Self {
        let mut row = Self {
            narrow: terms.filter(|&(_, value)| value != 0).collect(),
            wide: Vec::new(),
        };
        row.sort();
        row
    }

    /// Collects entries with distinct columns, dropping zeros.
    pub(super) fn from_integers(terms: impl Iterator<Item = (usize, BigInt)>) -> Self {
        let mut row = Self::default();
        for (column, value) in terms {
            match i64::try_from(&value) {
                Ok(0) => {}
                Ok(value) => row.narrow.push((column, value)),
                Err(_) => row.wide.push((column, value)),
            }
        }
        row.sort();
        row
    }

    fn sort(&mut self) {
        self.narrow.sort_unstable_by_key(|&(column, _)| column);
        self.wide.sort_unstable_by_key(|&(column, _)| column);
    }

    /// Entries whose coefficient fits in a word.
    pub(super) fn narrow(&self) -> &[(usize, i64)] {
        &self.narrow
    }

    /// Entries whose coefficient does not fit in a word.
    pub(super) fn wide(&self) -> &[(usize, BigInt)] {
        &self.wide
    }

    /// Number of nonzero entries.
    fn len(&self) -> usize {
        self.narrow.len() + self.wide.len()
    }

    /// Product with a dense vector, or `None` when the vector is too short.
    fn dot(&self, values: &[BigInt]) -> Option<BigInt> {
        let mut total = BigInt::ZERO;
        for &(column, coefficient) in &self.narrow {
            match coefficient {
                1 => total += values.get(column)?,
                -1 => total -= values.get(column)?,
                _ => total += values.get(column)? * coefficient,
            }
        }
        for (column, coefficient) in &self.wide {
            total += values.get(*column)? * coefficient;
        }
        Some(total)
    }
}

/// A square sparse matrix stored by rows.
#[derive(Clone, Debug)]
pub(super) struct Matrix {
    rows: Vec<Row>,
}

impl Matrix {
    /// Wraps `rows`, whose columns must be below their number.
    pub(super) fn new(rows: Vec<Row>) -> Self {
        Self { rows }
    }

    /// Number of rows, and of columns.
    pub(super) fn dimension(&self) -> usize {
        self.rows.len()
    }

    /// The rows in order.
    pub(super) fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Number of nonzero entries.
    pub(super) fn entries(&self) -> usize {
        self.rows.iter().map(Row::len).sum()
    }

    /// The transposed matrix.
    pub(super) fn transpose(&self) -> Self {
        let mut columns = vec![Row::default(); self.dimension()];
        for (index, row) in self.rows.iter().enumerate() {
            // Rows are visited in order, so every column comes out sorted.
            for &(column, value) in &row.narrow {
                if let Some(target) = columns.get_mut(column) {
                    target.narrow.push((index, value));
                }
            }
            for (column, value) in &row.wide {
                if let Some(target) = columns.get_mut(*column) {
                    target.wide.push((index, value.clone()));
                }
            }
        }
        Self { rows: columns }
    }

    /// Whether the matrix maps `solution` to `constants`, decided in exact arithmetic.
    pub(super) fn maps_to(&self, solution: &ScaledSolution, constants: &[BigInt]) -> bool {
        self.rows.iter().zip(constants).all(|(row, constant)| {
            row.dot(solution.numerators()) == Some(constant * solution.denominator())
        })
    }
}
