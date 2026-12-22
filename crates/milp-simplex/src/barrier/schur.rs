//! Sherman-Morrison-Woodbury border that folds separated dense columns back into the factor.
//!
//! With `M = L D Lᵀ` the sparse part and `V = L⁻¹ A_D`, the full system `M + A_D W A_Dᵀ` is solved
//! through the small dense matrix `S = W⁻¹ + Vᵀ D⁻¹ V`. Forming it from `V` keeps it symmetric and
//! positive definite by construction, and one solve needs a single forward and backward pass.

use milp_core::clock;
use milp_core::index::Key as _;

use super::{kernel, numeric, symbolic};
use crate::{session, slot, sparse};

const SITE: &str = "barrier::schur";
// Large enough to keep the border well conditioned, small enough for the outer iterations to undo.
const SHARE: f64 = 1e-9;

/// Dense border over the separated columns.
#[derive(Clone, Debug)]
pub(super) struct Border {
    columns: Vec<u32>,
    // `V` by columns, each in elimination order.
    reduced: Vec<Vec<f64>>,
    // Lower triangle of the dense `L D Lᵀ` of `S` by rows, unit diagonal left out.
    lower: Vec<Vec<f64>>,
    pivot: Vec<f64>,
}

impl Border {
    /// Prepares the border for the columns `kept` leaves out.
    pub(super) fn new(
        kept: &[bool],
        symbolic: &symbolic::Symbolic,
    ) -> Result<Border, session::InvariantError> {
        let columns = (0_u32..)
            .zip(kept)
            .filter_map(|(column, &keep)| (!keep).then_some(column))
            .collect::<Vec<u32>>();

        Ok(Border {
            reduced: vec![vec![0.0; symbolic.dimension()]; columns.len()],
            lower: (0..columns.len()).map(|row| vec![0.0; row]).collect(),
            pivot: vec![1.0; columns.len()],
            columns,
        })
    }

    pub(super) fn width(&self) -> usize {
        self.columns.len()
    }

    /// Adds a small share of the separated columns' own diagonal to `shifts`, in elimination
    /// order, so that a row only they cover still has a usable pivot in the sparse part.
    pub(super) fn lift(
        &self,
        by_column: &sparse::Lines<slot::Row, f64>,
        symbolic: &symbolic::Symbolic,
        weights: &[f64],
        shifts: &mut [f64],
    ) -> Result<(), session::InvariantError> {
        for &column in &self.columns {
            let weight = SHARE * kernel::at(weights, column as usize, SITE)?;
            for (row, value) in by_column.line(column).into_iter().flatten() {
                let at = kernel::at(symbolic.position(), row.slot(), SITE)?;
                *kernel::at_mut(shifts, at as usize, SITE)? += weight * value * value;
            }
        }
        Ok(())
    }

    /// Rebuilds `V` and factors `S` for the current sparse factor and column weights.
    pub(super) fn refactor(
        &mut self,
        by_column: &sparse::Lines<slot::Row, f64>,
        symbolic: &symbolic::Symbolic,
        factor: &numeric::Factor,
        weights: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<numeric::Ended, session::InvariantError> {
        for (&column, reduced) in self.columns.iter().zip(&mut self.reduced) {
            reduced.fill(0.0);
            for (row, value) in by_column.line(column).into_iter().flatten() {
                let at = kernel::at(symbolic.position(), row.slot(), SITE)?;
                *kernel::at_mut(reduced, at as usize, SITE)? = value;
            }
            factor.forward(symbolic, reduced)?;
            clock.record(
                clock::CounterFamily::Factorisation,
                kernel::ops(symbolic.entries() + symbolic.dimension()),
            );
            if clock.is_frame_expired() {
                return Ok(numeric::Ended::Expired);
            }
        }

        for row in 0..self.columns.len() {
            let mut line = Vec::with_capacity(row + 1);
            let own = self
                .reduced
                .get(row)
                .ok_or(session::InvariantError { at: SITE })?;
            for other in self.reduced.iter().take(row + 1) {
                let entry: f64 = own
                    .iter()
                    .zip(other)
                    .zip(factor.pivots())
                    .map(|((a, b), pivot)| a * b / pivot)
                    .sum();
                line.push(entry);
            }
            clock.record(
                clock::CounterFamily::Factorisation,
                kernel::ops((row + 1) * (symbolic.dimension() + row + 1)),
            );
            let column = kernel::at(&self.columns, row, SITE)?;
            *kernel::at_mut(&mut line, row, SITE)? +=
                1.0 / kernel::at(weights, column as usize, SITE)?;
            if !self.eliminate(row, line)? {
                return Ok(numeric::Ended::Overflow);
            }
        }
        Ok(numeric::Ended::Factored)
    }

    // Row `row` of the dense factor from the same row of `S`; `false` when its pivot is unusable.
    fn eliminate(
        &mut self,
        row: usize,
        mut line: Vec<f64>,
    ) -> Result<bool, session::InvariantError> {
        for column in 0..row {
            let earlier = self
                .lower
                .get(column)
                .ok_or(session::InvariantError { at: SITE })?;
            let known = kernel::dot(earlier, &line);
            *kernel::at_mut(&mut line, column, SITE)? -= known;
        }
        let mut pivot = kernel::at(&line, row, SITE)?;
        line.truncate(row);
        for (entry, earlier) in line.iter_mut().zip(&self.pivot) {
            let scaled = *entry / earlier;
            pivot -= *entry * scaled;
            *entry = scaled;
        }
        *kernel::at_mut(&mut self.pivot, row, SITE)? = pivot;
        *kernel::at_mut(&mut self.lower, row, SITE)? = line;

        Ok(pivot.is_finite() && pivot > 0.0)
    }

    /// Corrects a forward-solved right-hand side so the backward pass solves the full system.
    pub(super) fn correct(
        &self,
        factor: &numeric::Factor,
        x: &mut [f64],
    ) -> Result<(), session::InvariantError> {
        let mut inner: Vec<f64> = Vec::with_capacity(self.width());
        for (reduced, lower) in self.reduced.iter().zip(&self.lower) {
            let gathered: f64 = reduced
                .iter()
                .zip(x.iter())
                .zip(factor.pivots())
                .map(|((a, b), pivot)| a * b / pivot)
                .sum();
            inner.push(gathered - kernel::dot(lower, &inner));
        }
        for (entry, pivot) in inner.iter_mut().zip(&self.pivot) {
            *entry /= pivot;
        }
        for (row, lower) in self.lower.iter().enumerate().rev() {
            let own = kernel::at(&inner, row, SITE)?;
            for (entry, value) in inner.iter_mut().zip(lower) {
                *entry -= own * value;
            }
        }
        for (reduced, own) in self.reduced.iter().zip(&inner) {
            for (entry, value) in x.iter_mut().zip(reduced) {
                *entry -= own * value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::barrier::{fixture, graph, numeric, order, problem, schur, symbolic, weighted};
    use crate::{slot, sparse};

    // A band of short columns with `dense` full ones, all but the short ones separated.
    #[test]
    fn a_bordered_solve_inverts_the_whole_product_at_every_width() {
        for (rows, dense) in [(12_u32, 1_u32), (40, 4), (150, 20)] {
            let mut lines: Vec<Vec<(slot::Row, f64)>> = (0..rows)
                .map(|row| {
                    let next = (row + 1) % rows;
                    [(row.min(next), 2.0), (row.max(next), -0.5)]
                        .map(|(row, value)| (slot::Row::from_slot(row), value))
                        .to_vec()
                })
                .collect();
            lines.extend((0..dense).map(|column| {
                (0..rows)
                    .map(|row| {
                        let value = f64::from((row * (column + 3) + column) % 7) - 2.5;
                        (slot::Row::from_slot(row), value)
                    })
                    .collect()
            }));
            let kept: Vec<bool> = (0..rows + dense).map(|column| column < rows).collect();
            let weights: Vec<f64> = (0..rows + dense)
                .map(|column| 0.5 + f64::from(column % 4))
                .collect();
            let by_column = sparse::Lines::from_lines(lines);
            let by_row = by_column.transposed::<slot::Var>(rows);

            let mut clock = fixture::clock();
            let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
                .unwrap()
                .unwrap();
            let order = order::minimum_degree(&graph, &mut clock).unwrap().unwrap();
            let symbolic = symbolic::Symbolic::analyse(&graph, &order, &mut clock)
                .unwrap()
                .unwrap();
            let matrix = weighted::Weighted::new(&by_column, &kept, &symbolic).unwrap();
            let mut factor = numeric::Factor::new(&symbolic);
            let shifts = vec![0.0; rows as usize];
            let ended = factor.refactor(&symbolic, &matrix, &weights, &shifts, &mut clock);
            assert_eq!(ended, Ok(numeric::Ended::Factored));
            let mut border = schur::Border::new(&kept, &symbolic).unwrap();
            assert_eq!(border.width(), dense as usize);
            let ended = border.refactor(&by_column, &symbolic, &factor, &weights, &mut clock);
            assert_eq!(ended, Ok(numeric::Ended::Factored));

            let rhs: Vec<f64> = (0..rows).map(|row| f64::from(row % 3) - 1.0).collect();
            let mut inner = fixture::picked(&rhs, symbolic.order());
            factor.forward(&symbolic, &mut inner).unwrap();
            border.correct(&factor, &mut inner).unwrap();
            factor.backward(&symbolic, &mut inner).unwrap();
            let y = fixture::picked(&inner, symbolic.position());

            let mut product = problem::gather(&by_column, &y).unwrap();
            for (entry, weight) in product.iter_mut().zip(&weights) {
                *entry *= weight;
            }
            for (found, wanted) in problem::gather(&by_row, &product).unwrap().iter().zip(&rhs) {
                assert!(
                    (found - wanted).abs() < 1e-8,
                    "{rows} rows, {dense} dense: {found} is not {wanted}"
                );
            }
        }
    }

    #[test]
    fn a_lift_gives_rows_only_dense_columns_cover_a_positive_shift() {
        let by_column = sparse::Lines::from_lines([
            vec![(slot::Row::from_slot(0), 1.0)],
            (0..3)
                .map(|row| (slot::Row::from_slot(row), f64::from(row) + 1.0))
                .collect(),
        ]);
        let by_row = by_column.transposed::<slot::Var>(3);
        let kept = [true, false];
        let mut clock = fixture::clock();
        let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
            .unwrap()
            .unwrap();
        let symbolic = symbolic::Symbolic::analyse(&graph, &[0, 1, 2], &mut clock)
            .unwrap()
            .unwrap();
        let border = schur::Border::new(&kept, &symbolic).unwrap();
        let mut shifts = vec![0.0; 3];
        border
            .lift(&by_column, &symbolic, &[1.0, 2.0], &mut shifts)
            .unwrap();

        let by_row = fixture::picked(&shifts, symbolic.position());
        for (shift, own) in by_row.iter().zip([1.0, 4.0, 9.0]) {
            assert!((shift - 2.0 * own * schur::SHARE).abs() < 1e-20);
        }
    }
}
