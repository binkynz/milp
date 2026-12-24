//! Normal-equations adjacency of `A Aᵀ` and the dense-column split that keeps it sparse.
//!
//! A column with `d` entries makes its rows a clique, so it alone costs a factor at least
//! `d³ / 3` operations. [`split`] weighs that against the bordered solves each separated column
//! adds, and moves the longest columns out only while the estimate falls clearly.
//!
//! # References
//!
//! - Knud D. Andersen (1996). A modified Schur-complement method for handling dense columns in interior-point methods for linear programming. ACM Transactions on Mathematical Software 22(3):348-356.

use milp_core::clock;
use milp_core::index::Key as _;

use super::kernel;
use crate::{session, slot, sparse};

const SITE: &&str = &"barrier::graph";

// Separated columns condition the bordered system worse than the plain one, so the estimate must
// fall by this factor before any column leaves the sparse part.
const SPLIT_GAIN: f64 = 4.0;

/// Symmetric adjacency without diagonal entries: the neighbours of each vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Graph {
    start: Vec<usize>,
    adjacent: Vec<u32>,
}

impl Graph {
    /// Adjacency of `A Aᵀ` over the columns `kept` marks, or `None` once the clock frame expires.
    pub(super) fn normal(
        by_row: &sparse::Lines<slot::Var, f64>,
        by_column: &sparse::Lines<slot::Row, f64>,
        kept: &[bool],
        clock: &mut clock::DetClock,
    ) -> Result<Option<Graph>, session::InvariantError> {
        let rows = by_row.count();
        let mut seen = vec![u32::MAX; rows as usize];
        let mut start = Vec::with_capacity(rows as usize + 1);
        let mut adjacent = Vec::new();
        start.push(0);

        for row in 0..rows {
            *kernel::at_mut(&mut seen, row as usize, SITE)? = row;
            let mut work = 1;
            for (column, _) in by_row.line(row).into_iter().flatten() {
                if !kernel::at(kept, column.slot(), SITE)? {
                    continue;
                }
                let column = kernel::narrow(column.slot(), SITE)?;
                for (other, _) in by_column.line(column).into_iter().flatten() {
                    work += 1;
                    let mark = kernel::at_mut(&mut seen, other.slot(), SITE)?;
                    if *mark != row {
                        *mark = row;
                        adjacent.push(kernel::narrow(other.slot(), SITE)?);
                    }
                }
            }
            start.push(adjacent.len());
            // Every entry is read and marked.
            kernel::Step::Walk.charge(clock, 2 * work);
            if clock.is_frame_expired() {
                return Ok(None);
            }
        }
        Ok(Some(Graph { start, adjacent }))
    }

    pub(super) fn vertices(&self) -> u32 {
        u32::try_from(self.start.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    /// Off-diagonal entries of the lower triangle.
    pub(super) fn edges(&self) -> usize {
        self.adjacent.len() / 2
    }

    pub(super) fn neighbours(&self, vertex: u32) -> Result<&[u32], session::InvariantError> {
        let begin = kernel::at(&self.start, vertex as usize, SITE)?;
        let end = kernel::at(&self.start, vertex as usize + 1, SITE)?;

        kernel::span(&self.adjacent, begin, end, SITE)
    }
}

/// Marks the columns of a matrix with `rows` rows that stay in the sparse normal equations.
///
/// Every unmarked column is handled by the bordered dense system in [`super::schur`].
pub(super) fn split(by_column: &sparse::Lines<slot::Row, f64>, rows: u32) -> Vec<bool> {
    let columns = by_column.count();
    let mut lengths: Vec<(usize, u32)> = (0..columns)
        .map(|column| (by_column.length(column).unwrap_or(0), column))
        .collect();
    lengths.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let rows = f64::from(rows);
    let mut pairs: f64 = lengths.iter().map(|&(length, _)| square(length)).sum();
    let whole = estimate(0.0, lengths.first().map_or(0, |head| head.0), pairs, rows);
    let mut best = (whole / SPLIT_GAIN, 0_usize);
    let mut moved = 0.0;
    for (count, &(length, _)) in (1_usize..).zip(&lengths) {
        pairs -= square(length);
        moved += 1.0;
        // The border alone already costs more than the best split, and only grows from here.
        if border(moved, 0.0, rows) > best.0 {
            break;
        }
        let next = lengths.get(count).map_or(0, |head| head.0);
        let cost = estimate(moved, next, pairs.max(0.0), rows);
        if cost < best.0 {
            best = (cost, count);
        }
    }

    let mut kept = vec![true; columns as usize];
    for &(_, column) in lengths.iter().take(best.1) {
        if let Some(keep) = kept.get_mut(column as usize) {
            *keep = false;
        }
    }
    kept
}

fn square(length: usize) -> f64 {
    (length as f64) * (length as f64)
}

// Operations of one factorization with `moved` columns separated, when the longest remaining
// column has `longest` entries and the remaining columns have `pairs` entry pairs.
fn estimate(moved: f64, longest: usize, pairs: f64, rows: f64) -> f64 {
    let clique = square(longest) * (longest as f64) / 3.0;
    let factor = (0.5 * pairs).min(0.5 * rows * rows) + rows;

    clique + 0.5 * pairs + rows + border(moved, factor, rows)
}

fn border(moved: f64, factor: f64, rows: f64) -> f64 {
    moved * factor + 0.5 * moved * moved * rows + moved * moved * moved / 3.0
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::barrier::graph;
    use crate::{slot, sparse};

    fn columns(lines: &[Vec<u32>]) -> sparse::Lines<slot::Row, f64> {
        sparse::Lines::from_lines(
            lines
                .iter()
                .map(|line| line.iter().map(|&row| (slot::Row::from_slot(row), 1.0))),
        )
    }

    fn clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    #[test]
    fn adjacency_joins_rows_that_share_a_kept_column() {
        let by_column = columns(&[vec![0, 1], vec![1, 2], vec![0, 3]]);
        let by_row = by_column.transposed::<slot::Var>(4);
        let graph = graph::Graph::normal(&by_row, &by_column, &[true, true, false], &mut clock())
            .unwrap()
            .unwrap();

        assert_eq!(graph.vertices(), 4);
        assert_eq!(graph.edges(), 2);
        assert_eq!(graph.neighbours(1).unwrap(), &[0, 2]);
        assert!(graph.neighbours(3).unwrap().is_empty());
    }

    #[test]
    fn an_expired_frame_stops_the_graph_build() {
        let by_column = columns(&[vec![0, 1]]);
        let by_row = by_column.transposed::<slot::Var>(2);
        let mut clock = clock();
        let mut frame = clock.push_frame_sub_ticks(1);

        assert_eq!(
            graph::Graph::normal(&by_row, &by_column, &[true], frame.clock_mut()),
            Ok(None)
        );
    }

    #[test]
    fn linking_columns_leave_the_sparse_part_at_every_scale() {
        for rows in [40_u32, 160, 640] {
            for linking in [0_usize, 1, 2, 5] {
                let mut lines: Vec<Vec<u32>> =
                    (0..rows).map(|row| vec![row, (row + 1) % rows]).collect();
                lines.extend((0..linking).map(|_| (0..rows).collect()));
                let kept = graph::split(&columns(&lines), rows);

                assert_eq!(
                    kept.iter().filter(|&&keep| !keep).count(),
                    linking,
                    "{rows} rows, {linking} linking columns"
                );
            }
        }
    }

    #[test]
    fn a_uniformly_long_matrix_keeps_every_column() {
        let lines: Vec<Vec<u32>> = (0..30).map(|_| (0..30).collect()).collect();

        assert!(graph::split(&columns(&lines), 30).iter().all(|&keep| keep));
    }
}
