//! Sparse triangular factorization modulo a prime.
//!
//! Pivots minimize the Markowitz count `(row entries - 1) * (column entries - 1)`, an upper bound
//! on the fill-in of the step, over a few of the shortest rows and columns. No pivot is
//! numerically better than another in a finite field, so sparsity is the only criterion. The
//! factors solve with the matrix and with its transpose.
//!
//! # References
//!
//! - H. M. Markowitz (1957), "The elimination form of the inverse and its application to linear
//!   programming", *Management Science* 3(3):255-269.

use std::collections::BTreeSet;
use std::mem;
use std::ops::Range;

use super::field::Field;
use crate::integer::word;
use crate::linear::matrix::Matrix;
use crate::linear::{Error, Options};

/// Rows, and columns, inspected per pivot.
const SEARCH: usize = 8;

/// Products of two residues that a double word can sum: each is below `2^122`.
const LAZY_PRODUCTS: usize = 64;

/// Which of the two systems of a matrix to solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    /// `A x = b`.
    Primal,
    /// `A^T y = c`.
    Transposed,
}

/// The row operations and the pivot rows of a complete elimination, in order.
pub(crate) struct Factor<F> {
    steps: Vec<Step<F>>,
    /// Multiples of the pivot row subtracted from other rows, as `(row, multiple)`.
    lower: Vec<(usize, F)>,
    /// Pivot rows without the pivot, as `(column, value)`.
    upper: Vec<(usize, F)>,
}

/// One elimination step; the ranges index [`Factor::lower`] and [`Factor::upper`].
struct Step<F> {
    row: usize,
    column: usize,
    /// Inverse of the pivot.
    inverse: F,
    lower: Range<usize>,
    upper: Range<usize>,
}

impl<F: Field> Factor<F> {
    /// Factors `matrix`, or returns `None` when it is singular modulo the prime.
    pub(super) fn new(matrix: &Matrix, options: &mut Options<'_>) -> Result<Option<Self>, Error> {
        options.spend(word::usize_to_u64(matrix.entries()))?;
        let mut elimination = Elimination::new(matrix);
        for _ in 0..matrix.dimension() {
            let Some((row, column)) = elimination.select() else {
                return Ok(None);
            };
            options.spend(elimination.cost(row, column))?;
            if elimination.eliminate(row, column).is_none() {
                return Ok(None);
            }
        }
        Ok(Some(elimination.factor))
    }

    /// Entries visited by one solve.
    pub(super) fn entries(&self) -> usize {
        self.steps.len() + self.lower.len() + self.upper.len()
    }

    /// Solves with the matrix or its transpose. All slices have one slot per unknown; `work` is
    /// scratch space. Returns `None` only if a slice is too short.
    pub(super) fn solve(
        &self,
        side: Side,
        constants: &[F],
        work: &mut Vec<F>,
        solution: &mut [F],
    ) -> Option<()> {
        work.clear();
        work.extend_from_slice(constants);
        match side {
            Side::Primal => self.solve_primal(work, solution),
            Side::Transposed => self.solve_transposed(work, solution),
        }
    }

    fn solve_primal(&self, work: &mut [F], solution: &mut [F]) -> Option<()> {
        for step in &self.steps {
            let pivot = *work.get(step.row)?;
            if pivot != F::ZERO {
                subtract(self.lower.get(step.lower.clone())?, pivot, work)?;
            }
        }
        for step in self.steps.iter().rev() {
            let known = dot(self.upper.get(step.upper.clone())?, solution)?;
            let value = (*work.get(step.row)? - known) * step.inverse;
            *solution.get_mut(step.column)? = value;
        }
        Some(())
    }

    fn solve_transposed(&self, work: &mut [F], solution: &mut [F]) -> Option<()> {
        for step in &self.steps {
            let value = *work.get(step.column)? * step.inverse;
            *solution.get_mut(step.row)? = value;
            if value != F::ZERO {
                subtract(self.upper.get(step.upper.clone())?, value, work)?;
            }
        }
        for step in self.steps.iter().rev() {
            let known = dot(self.lower.get(step.lower.clone())?, solution)?;
            let slot = solution.get_mut(step.row)?;
            *slot = *slot - known;
        }
        Some(())
    }
}

/// Subtracts `scale * terms` from `target`.
fn subtract<F: Field>(terms: &[(usize, F)], scale: F, target: &mut [F]) -> Option<()> {
    for &(place, value) in terms {
        let slot = target.get_mut(place)?;
        *slot = *slot - value * scale;
    }
    Some(())
}

/// Sum of `terms` times `values`, reduced only once per block of products.
fn dot<F: Field>(terms: &[(usize, F)], values: &[F]) -> Option<F> {
    let mut total = F::ZERO;
    for block in terms.chunks(LAZY_PRODUCTS) {
        let mut sum = 0_u128;
        for &(place, value) in block {
            sum += u128::from(value.value()) * u128::from(values.get(place)?.value());
        }
        total = total - F::reduce(sum);
    }
    Some(-total)
}

/// State of one column during elimination.
struct Column<F> {
    /// Rows with an entry here. Rows already used as pivots are not removed.
    rows: Vec<usize>,
    /// Entries in the rows that remain.
    degree: usize,
    /// Entry of the current pivot row.
    pivot: F,
    /// Last row update that met the pivot row here.
    mark: usize,
}

/// The remaining submatrix and the factors found so far.
struct Elimination<F> {
    rows: Vec<Vec<(usize, F)>>,
    remaining: Vec<bool>,
    columns: Vec<Column<F>>,
    /// Remaining rows and columns by number of entries, then index.
    row_queue: BTreeSet<(usize, usize)>,
    column_queue: BTreeSet<(usize, usize)>,
    /// Row updates so far.
    updates: usize,
    factor: Factor<F>,
}

impl<F: Field> Elimination<F> {
    fn new(matrix: &Matrix) -> Self {
        let dimension = matrix.dimension();
        let mut columns: Vec<Column<F>> = (0..dimension)
            .map(|_| Column {
                rows: Vec::new(),
                degree: 0,
                pivot: F::ZERO,
                mark: 0,
            })
            .collect();
        let mut rows = Vec::with_capacity(dimension);
        for (index, row) in matrix.rows().iter().enumerate() {
            let narrow = row.narrow().iter();
            let wide = row.wide().iter();
            let entries: Vec<(usize, F)> = narrow
                .map(|&(column, value)| (column, F::from_i128(i128::from(value))))
                .chain(wide.map(|(column, value)| (*column, F::from_bigint(value))))
                .filter(|&(_, value)| value != F::ZERO)
                .collect();
            for &(column, _) in &entries {
                if let Some(column) = columns.get_mut(column) {
                    column.rows.push(index);
                    column.degree += 1;
                }
            }
            rows.push(entries);
        }
        let by_length = |(index, length): (usize, usize)| (length, index);
        Self {
            row_queue: rows
                .iter()
                .map(Vec::len)
                .enumerate()
                .map(by_length)
                .collect(),
            column_queue: columns
                .iter()
                .map(|column| column.degree)
                .enumerate()
                .map(by_length)
                .collect(),
            remaining: vec![true; dimension],
            rows,
            columns,
            updates: 0,
            factor: Factor {
                steps: Vec::with_capacity(dimension),
                lower: Vec::new(),
                upper: Vec::new(),
            },
        }
    }

    /// Chooses the next pivot as `(row, column)`, or returns `None` when a row or column is empty.
    fn select(&self) -> Option<(usize, usize)> {
        let &(shortest_row, _) = self.row_queue.first()?;
        let &(shortest_column, _) = self.column_queue.first()?;
        // Fewer entries than one means the matrix is singular.
        let row_floor = shortest_row.checked_sub(1)?;
        let column_floor = shortest_column.checked_sub(1)?;

        let mut best: Option<(usize, usize, usize)> = None;
        let mut offer = |candidate: (usize, usize, usize)| {
            if best.is_none_or(|current| candidate < current) {
                best = Some(candidate);
            }
            // No candidate can beat this count.
            best.is_some_and(|(count, _, _)| count <= row_floor * column_floor)
        };
        for &(length, row) in self.row_queue.iter().take(SEARCH) {
            for &(column, _) in self.rows.get(row)? {
                let degree = self.columns.get(column)?.degree;
                if offer(((length - 1) * (degree - 1), row, column)) {
                    return Some((row, column));
                }
            }
        }
        for &(degree, column) in self.column_queue.iter().take(SEARCH) {
            for &row in &self.columns.get(column)?.rows {
                if *self.remaining.get(row)? {
                    let length = self.rows.get(row)?.len();
                    if offer(((length - 1) * (degree - 1), row, column)) {
                        return Some((row, column));
                    }
                }
            }
        }
        best.map(|(_, row, column)| (row, column))
    }

    /// Estimated word operations of eliminating with the given pivot.
    fn cost(&self, row: usize, column: usize) -> u64 {
        let length = word::usize_to_u64(self.rows.get(row).map_or(0, Vec::len));
        let degree = word::usize_to_u64(self.columns.get(column).map_or(0, |column| column.degree));
        length.saturating_mul(degree)
    }

    /// Eliminates `column` from every remaining row but `row`. Returns `None` only if the internal
    /// indices disagree.
    fn eliminate(&mut self, row: usize, column: usize) -> Option<()> {
        let pivot_row = mem::take(self.rows.get_mut(row)?);
        self.row_queue.remove(&(pivot_row.len(), row));
        *self.remaining.get_mut(row)? = false;

        let upper_start = self.factor.upper.len();
        let lower_start = self.factor.lower.len();
        let mut inverse = None;
        for (at, value) in pivot_row {
            let state = self.columns.get_mut(at)?;
            // Only columns of the pivot row change their degree, so they leave the queue meanwhile.
            self.column_queue.remove(&(state.degree, at));
            state.degree -= 1;
            if at == column {
                inverse = value.inverse();
            } else {
                state.pivot = value;
                self.factor.upper.push((at, value));
            }
        }
        let inverse = inverse?;
        let upper = upper_start..self.factor.upper.len();

        for target in mem::take(&mut self.columns.get_mut(column)?.rows) {
            if *self.remaining.get(target)? {
                self.update_row(target, column, inverse, upper.clone())?;
            }
        }
        for &(at, _) in self.factor.upper.get(upper.clone())? {
            let state = self.columns.get_mut(at)?;
            state.pivot = F::ZERO;
            self.column_queue.insert((state.degree, at));
        }
        self.factor.steps.push(Step {
            row,
            column,
            inverse,
            lower: lower_start..self.factor.lower.len(),
            upper,
        });
        Some(())
    }

    /// Subtracts the multiple of the pivot row that clears `column` from the row `target`.
    fn update_row(
        &mut self,
        target: usize,
        column: usize,
        inverse: F,
        upper: Range<usize>,
    ) -> Option<()> {
        let mut row = mem::take(self.rows.get_mut(target)?);
        self.row_queue.remove(&(row.len(), target));
        let &(_, entry) = row.iter().find(|&&(at, _)| at == column)?;
        let factor = entry * inverse;
        self.factor.lower.push((target, factor));

        self.updates += 1;
        let mark = self.updates;
        let columns = &mut self.columns;
        row.retain_mut(|(at, value)| {
            if *at == column {
                return false;
            }
            let Some(state) = columns.get_mut(*at).filter(|state| state.pivot != F::ZERO) else {
                return true;
            };
            state.mark = mark;
            *value = *value - factor * state.pivot;
            let kept = *value != F::ZERO;
            if !kept {
                state.degree -= 1;
                state.rows.retain(|&other| other != target);
            }
            kept
        });
        for &(at, value) in self.factor.upper.get(upper)? {
            let state = columns.get_mut(at)?;
            if state.mark != mark {
                row.push((at, -(factor * value)));
                state.degree += 1;
                state.rows.push(target);
            }
        }
        self.row_queue.insert((row.len(), target));
        *self.rows.get_mut(target)? = row;
        Some(())
    }
}
