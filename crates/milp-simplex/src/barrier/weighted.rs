//! The matrix of the normal equations in elimination order, with the columns left out of them.
//!
//! With `A = [K S]` for the columns `K` kept in and `S` left out, the matrix is
//! `[K W Kᵀ + δI, S; Sᵀ, -W⁻¹]`, rows and columns mixed as the order says. Eliminating its lower
//! right block gives `A W Aᵀ + δI`. It is quasidefinite: under any order the pivots of the rows are
//! positive and those of the columns negative.

use milp_core::index::Key as _;

use super::coord::{ColIdx, EqIdx, PermIdx};
use super::{kernel, lanes, pass, symbolic};
use crate::{session, sparse};

const SITE: &&str = &"barrier::weighted";

/// The weighted matrix over elimination positions.
#[derive(Clone, Debug)]
pub(super) struct Weighted {
    // Kept columns hold their rows ascending, so the entries from any row on are a suffix.
    by_column: sparse::Lines<PermIdx, f64>,
    start: Vec<usize>,
    // For each row, its columns and the entry's offset within the column.
    entries: Vec<(ColIdx, u32)>,
    // The entries of `S` and `Sᵀ`, by position.
    apart: sparse::Lines<PermIdx, f64>,
    // The column left out at each position, or `ColIdx::NONE` at that of a row.
    column: Vec<ColIdx>,
    // The position of each column left out, or `PermIdx::NONE` for one kept.
    outside: Vec<PermIdx>,
    // Positions whose column of the factor reaches a column left out.
    coupled: Vec<bool>,
}

/// What a diagonal entry says about the pivot to come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Diagonal {
    /// That of a row, by its diagonal in `A W Aᵀ`.
    Row(f64),
    /// That of a row eliminated before a column left out that it, or a row before it, covers. Its
    /// pivot may cancel although the row is not dependent.
    Coupled(f64),
    /// That of a column left out. Its pivot is no more than this.
    Column(f64),
}

impl Weighted {
    /// Permutes the columns `kept` marks, and the others that follow the rows as vertices of
    /// `symbolic`, into its order.
    pub(super) fn new(
        by_column: &sparse::Lines<EqIdx, f64>,
        kept: &[bool],
        symbolic: &symbolic::Symbolic,
    ) -> Result<Weighted, session::InvariantError> {
        let dimension = symbolic.dimension();
        let left_out = kept.iter().filter(|&&keep| !keep).count();
        let mut vertex = dimension
            .checked_sub(left_out)
            .ok_or(session::InvariantError { at: SITE })?;
        let mut lines: Vec<Vec<(PermIdx, f64)>> = Vec::with_capacity(kept.len());
        let mut start = vec![0_usize; dimension + 1];
        let mut apart: Vec<Vec<(PermIdx, f64)>> = vec![Vec::new(); dimension];
        let mut columns = vec![ColIdx::NONE; dimension];
        let mut outside = vec![PermIdx::NONE; kept.len()];
        for (column, &keep) in ColIdx::all().zip(kept) {
            let mut line = Vec::new();
            for (row, value) in by_column.line(column.get()).into_iter().flatten() {
                let at = kernel::at(symbolic.position(), row.slot(), SITE)?;
                line.push((at, value));
            }
            if keep {
                line.sort_unstable_by_key(|&(row, _)| row);
                for &(row, _) in &line {
                    *kernel::at_mut(&mut start, row.slot() + 1, SITE)? += 1;
                }
                lines.push(line);
                continue;
            }
            let at = kernel::at(symbolic.position(), vertex, SITE)?;
            vertex += 1;
            *kernel::at_mut(&mut columns, at.slot(), SITE)? = column;
            *kernel::at_mut(&mut outside, column.slot(), SITE)? = at;
            for &(row, value) in &line {
                kernel::at_mut(&mut apart, row.slot(), SITE)?.push((at, value));
            }
            *kernel::at_mut(&mut apart, at.slot(), SITE)? = line;
            lines.push(Vec::new());
        }

        let mut total = 0;
        for slot in &mut start {
            total += *slot;
            *slot = total;
        }
        let mut next = start.clone();
        let mut entries = vec![(ColIdx::NONE, 0); total];
        for (column, line) in ColIdx::all().zip(&lines) {
            for (offset, &(row, _)) in (0_u32..).zip(line) {
                let slot = kernel::at_mut(&mut next, row.slot(), SITE)?;
                *kernel::at_mut(&mut entries, *slot, SITE)? = (column, offset);
                *slot += 1;
            }
        }

        Ok(Weighted {
            by_column: sparse::Lines::from_lines(lines),
            start,
            entries,
            apart: sparse::Lines::from_lines(apart),
            coupled: coupled(&columns, symbolic)?,
            column: columns,
            outside,
        })
    }

    /// The column left out at position `at`, or `None` for a row.
    pub(super) fn left_out(&self, at: PermIdx) -> Option<ColIdx> {
        let column = self.column.get(at.slot()).copied();

        column.filter(|&column| column != ColIdx::NONE)
    }

    /// The position of `column` if it is left out.
    pub(super) fn position(&self, column: ColIdx) -> Option<PermIdx> {
        let position = self.outside.get(column.slot()).copied();

        position.filter(|&at| at != PermIdx::NONE)
    }

    /// Adds the entries of position `at` from the diagonal on into `into`, at the places `local`
    /// gives them, with `shift` on the diagonal of a row. Also returns the steps taken.
    pub(super) fn scatter(
        &self,
        at: PermIdx,
        (weights, shift): (&[f64], f64),
        local: &[u32],
        into: &mut [f64],
    ) -> Result<(Diagonal, u64), session::InvariantError> {
        let begin = kernel::at(&self.start, at.slot(), SITE)?;
        let end = kernel::at(&self.start, at.slot() + 1, SITE)?;
        let mut count = 1;
        for &(column, offset) in kernel::span(&self.entries, begin, end, SITE)? {
            let (rows, values) = self
                .by_column
                .line_slices(column.get())
                .ok_or(session::InvariantError { at: SITE })?;
            let offset = offset as usize;
            let rows = kernel::span(rows, offset, rows.len(), SITE)?;
            let values = kernel::span(values, offset, values.len(), SITE)?;
            let scale = kernel::at(values, 0, SITE)? * kernel::at(weights, column.slot(), SITE)?;
            for (other, value) in rows.iter().zip(values) {
                let at = kernel::at(local, other.slot(), SITE)?;
                *kernel::at_mut(into, at as usize, SITE)? += scale * value;
            }
            count += kernel::ops(rows.len());
        }

        // What the columns left out add to the diagonal of a row once they are eliminated.
        let mut outside = 0.0;
        for (other, value) in self.apart(at) {
            if other > at {
                let place = kernel::at(local, other.slot(), SITE)?;
                *kernel::at_mut(into, place as usize, SITE)? += value;
            }
            if let Some(column) = self.left_out(other) {
                outside += kernel::at(weights, column.slot(), SITE)? * value * value;
            }
            count += 1;
        }
        let place = kernel::at(local, at.slot(), SITE)?;
        let diagonal = kernel::at_mut(into, place as usize, SITE)?;
        let kind = if let Some(column) = self.left_out(at) {
            *diagonal = -1.0 / kernel::at(weights, column.slot(), SITE)?;
            Diagonal::Column(*diagonal)
        } else {
            *diagonal += shift;
            let whole = *diagonal + outside;
            if kernel::at(&self.coupled, at.slot(), SITE)? {
                Diagonal::Coupled(whole)
            } else {
                Diagonal::Row(whole)
            }
        };
        Ok((kind, count))
    }

    /// The product of the matrix with every lane of `x`, with `shift` on the diagonal of the rows.
    pub(super) fn product<const N: usize>(
        &self,
        (weights, shift): (&[f64], f64),
        x: &[lanes::Lanes<N>],
    ) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
        let mut image = Vec::with_capacity(x.len());
        for (at, own) in PermIdx::all().zip(x) {
            let mut sum = match self.left_out(at) {
                Some(column) => {
                    let weight = kernel::at(weights, column.slot(), SITE)?;
                    own.map(|own| -own / weight)
                }
                None => lanes::scaled(*own, shift),
            };
            for (other, value) in self.apart(at) {
                let other = kernel::at(x, other.slot(), SITE)?;
                sum = lanes::plus(sum, lanes::scaled(other, value));
            }
            image.push(sum);
        }
        pass::through(&self.by_column, x, &mut image, |column, _, sum| {
            Ok(lanes::scaled(
                sum,
                kernel::at(weights, column.slot(), SITE)?,
            ))
        })?;
        Ok(image)
    }

    fn apart(&self, at: PermIdx) -> impl Iterator<Item = (PermIdx, f64)> + '_ {
        self.apart.line(at.get()).into_iter().flatten()
    }
}

// The rows of a column are those of the next one in its panel and that column itself.
fn coupled(
    columns: &[ColIdx],
    symbolic: &symbolic::Symbolic,
) -> Result<Vec<bool>, session::InvariantError> {
    let mut coupled = vec![false; columns.len()];
    for (panel, bounds) in symbolic.panels().windows(2).enumerate() {
        let &[begin, end] = bounds else {
            return Err(session::InvariantError { at: SITE });
        };
        let mut reaches = false;
        for row in symbolic.below(panel)? {
            reaches |= kernel::at(columns, row.slot(), SITE)? != ColIdx::NONE;
        }
        for at in (begin..end).rev() {
            *kernel::at_mut(&mut coupled, at, SITE)? = reaches;
            reaches |= kernel::at(columns, at, SITE)? != ColIdx::NONE;
        }
    }
    Ok(coupled)
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::{fixture, graph, numeric, problem, weighted};
    use crate::sparse;

    // A ring of short columns with `long` ones across it, all but the short ones left out.
    fn ring(rows: u32, long: u32) -> (sparse::Lines<EqIdx, f64>, Vec<bool>, Vec<f64>) {
        let mut lines: Vec<Vec<(EqIdx, f64)>> = (0..rows)
            .map(|row| {
                let next = (row + 1) % rows;
                [(row.min(next), 2.0), (row.max(next), -0.5)]
                    .map(|(row, value)| (EqIdx::from_slot(row), value))
                    .to_vec()
            })
            .collect();
        lines.extend((0..long).map(|column| {
            (0..rows)
                .map(|row| {
                    let value = f64::from((row * (column + 3) + column) % 7) - 2.5;
                    (EqIdx::from_slot(row), value)
                })
                .collect()
        }));
        let kept = (0..rows + long).map(|column| column < rows).collect();
        let weights = (0..rows + long)
            .map(|column| 0.5 + f64::from(column % 4))
            .collect();

        (sparse::Lines::from_lines(lines), kept, weights)
    }

    // Rows first, columns first and as the ordering has it: the matrix has pivots under them all.
    #[test]
    fn the_factor_inverts_the_whole_product_under_any_order() {
        for (rows, long) in [(12_u32, 0_u32), (12, 1), (40, 4), (150, 20)] {
            let (by_column, kept, weights) = ring(rows, long);
            let by_row = by_column.transposed::<ColIdx>(rows);
            let mut clock = fixture::clock();
            let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
                .unwrap()
                .unwrap();
            let forth = fixture::natural(rows + long);
            let back: Vec<EqIdx> = forth.iter().rev().copied().collect();
            for order in [forth, back, fixture::order(&graph, &mut clock)] {
                let symbolic = fixture::symbolic(&graph, &order, &mut clock);
                let matrix = weighted::Weighted::new(&by_column, &kept, &symbolic).unwrap();
                let mut factor = numeric::Factor::new(&symbolic);
                let ended = factor.refactor(&symbolic, &matrix, (&weights, 0.0), &mut clock);
                assert_eq!(ended, Ok(numeric::Ended::Factored));
                assert_eq!(factor.dependent(), 0);

                let mut rhs: Vec<f64> = (0..rows).map(|row| f64::from(row % 3) - 1.0).collect();
                rhs.resize((rows + long) as usize, 0.0);
                let wanted = fixture::picked(&rhs, symbolic.order());
                let mut inner = wanted.clone();
                let (single, _) = inner.as_chunks_mut::<1>();
                factor.forward(&symbolic, single).unwrap();
                factor.backward(&symbolic, single).unwrap();
                let image = matrix.product((&weights, 0.0), single).unwrap();
                let image = image.into_flattened();
                let mut y = fixture::picked(&inner, symbolic.position());
                y.truncate(rows as usize);
                let mut product = problem::gather(&by_column, &y).unwrap();
                for (entry, weight) in product.iter_mut().zip(&weights) {
                    *entry *= weight;
                }
                let product = problem::gather(&by_row, &product).unwrap();

                let pairs = image.iter().zip(&wanted).chain(product.iter().zip(&rhs));
                for (found, wanted) in pairs {
                    assert!(
                        (found - wanted).abs() < 1e-8,
                        "{rows} rows, {long} long: {found} is not {wanted}"
                    );
                }
            }
        }
    }

    // Two equal rows: dependent on their own, regular once a column left out tells them apart.
    #[test]
    fn only_a_row_no_column_left_out_can_tell_apart_is_dependent() {
        let row = EqIdx::from_slot;
        for (apart, dependent) in [(vec![(row(2), 1.0)], 1), (vec![(row(0), 1.0)], 0)] {
            let by_column = sparse::Lines::from_lines([
                vec![(row(0), 1.0), (row(1), 1.0)],
                vec![(row(2), 1.0)],
                apart,
            ]);
            let by_row = by_column.transposed::<ColIdx>(3);
            let kept = [true, true, false];
            let mut clock = fixture::clock();
            let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
                .unwrap()
                .unwrap();
            let symbolic = fixture::symbolic(&graph, &fixture::natural(4), &mut clock);
            let matrix = weighted::Weighted::new(&by_column, &kept, &symbolic).unwrap();
            let mut factor = numeric::Factor::new(&symbolic);
            let ended = factor.refactor(&symbolic, &matrix, (&[1.0; 3], 0.0), &mut clock);

            assert_eq!(ended, Ok(numeric::Ended::Factored));
            assert_eq!(factor.dependent(), dependent);
        }
    }
}
