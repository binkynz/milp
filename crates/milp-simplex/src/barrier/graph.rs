//! Adjacency of the normal equations `A Aᵀ` and the choice of the columns kept out of them.
//!
//! A column with `d` entries joins its rows into a clique of `d(d - 1) / 2` edges. Left out, it is a
//! vertex of its own with one edge to each of its rows, and the ordering decides when to eliminate
//! it: before its rows, which gives the clique after all, or later, when less is left to join.
//! [`split`] counts the edges either way. Cliques that lie on one another count once, so many like
//! columns stay in.
//!
//! # References
//!
//! - Robert J. Vanderbei (1995). Symmetric quasidefinite matrices. SIAM Journal on Optimization 5(1):100-113.
//! - Robert Fourer, Sanjay Mehrotra (1993). Solving symmetric indefinite systems in an interior-point method for linear programming. Mathematical Programming 62(1-3):15-39.

use milp_core::clock;
use milp_core::index::Key as _;

use super::coord::{ColIdx, EqIdx};
use super::kernel;
use crate::{session, sparse};

const SITE: &&str = &"barrier::graph";

// Edges a vertex of its own counts for: ordering and eliminating it takes as long as reading these.
const VERTEX: u64 = 10;
// Columns only leave where that divides the edges by more than this. Fewer edges fill less, but the
// vertices left out make for narrow panels and longer solves.
const GAIN: u64 = 2;

/// Symmetric adjacency without diagonal entries: the neighbours of each vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Graph {
    start: Vec<usize>,
    adjacent: Vec<EqIdx>,
}

impl Graph {
    /// Adjacency of `A Aᵀ` over the columns `kept` marks, or `None` once the clock frame expires.
    /// The other columns follow the rows as vertices next to the rows they cover.
    pub(super) fn normal(
        by_row: &sparse::Lines<ColIdx, f64>,
        by_column: &sparse::Lines<EqIdx, f64>,
        kept: &[bool],
        clock: &mut clock::DetClock,
    ) -> Result<Option<Graph>, session::InvariantError> {
        let rows = by_row.count();
        let mut vertex = rows;
        let mut apart = Vec::with_capacity(kept.len());
        for &keep in kept {
            apart.push((!keep).then_some(EqIdx::from_slot(vertex)));
            vertex += u32::from(!keep);
        }
        let mut seen = vec![EqIdx::NONE; rows as usize];
        let mut start = Vec::with_capacity(vertex as usize + 1);
        let mut adjacent = Vec::new();
        start.push(0);

        for row in EqIdx::all().take(rows as usize) {
            *kernel::at_mut(&mut seen, row.slot(), SITE)? = row;
            let mut work = 1;
            for (column, _) in by_row.line(row.get()).into_iter().flatten() {
                if let Some(vertex) = kernel::at(&apart, column.slot(), SITE)? {
                    adjacent.push(vertex);
                    work += 1;
                    continue;
                }
                for (other, _) in by_column.line(column.get()).into_iter().flatten() {
                    work += 1;
                    let mark = kernel::at_mut(&mut seen, other.slot(), SITE)?;
                    if *mark != row {
                        *mark = row;
                        adjacent.push(other);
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
        for (column, _) in (0_u32..).zip(kept).filter(|&(_, &keep)| !keep) {
            let rows = by_column.line(column).into_iter().flatten();
            adjacent.extend(rows.map(|(row, _)| row));
            start.push(adjacent.len());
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

    pub(super) fn neighbours(&self, vertex: EqIdx) -> Result<&[EqIdx], session::InvariantError> {
        let begin = kernel::at(&self.start, vertex.slot(), SITE)?;
        let end = kernel::at(&self.start, vertex.slot() + 1, SITE)?;

        kernel::span(&self.adjacent, begin, end, SITE)
    }
}

/// Marks the columns that stay in the normal equations, or returns `None` once the clock frame
/// expires. All of those left out are longer than any that stays.
pub(super) fn split(
    by_row: &sparse::Lines<ColIdx, f64>,
    by_column: &sparse::Lines<EqIdx, f64>,
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<bool>>, session::InvariantError> {
    let lengths: Vec<usize> = (0..by_column.count())
        .map(|column| by_column.length(column).unwrap_or(0))
        .collect();
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let mut count = vec![0_u64; longest + 1];
    for &length in &lengths {
        *kernel::at_mut(&mut count, length, SITE)? += 1;
    }
    let stars = |length: usize| -> Result<u64, session::InvariantError> {
        Ok(kernel::at(&count, length, SITE)?.saturating_mul(kernel::ops(length) + VERTEX))
    };
    let mut every = 0_u64;
    for length in 2..=longest {
        every = every.saturating_add(stars(length)?);
    }
    // A column longer than this makes a clique that is worth leaving them all out for.
    let worth = |edges: u64, whole: u64| edges.saturating_mul(GAIN) < whole;
    let clique = |length: usize| kernel::ops(length).saturating_mul(kernel::ops(length - 1)) / 2;
    let mut limit = longest;
    while limit > 1 && worth(every, clique(limit)) {
        limit -= 1;
    }

    // Twice the edges that columns of each length add to those of the shorter ones.
    let Some(added) = joined(by_row, by_column, (&lengths, limit), clock)? else {
        return Ok(None);
    };
    let mut edges = 0;
    let mut outside = every;
    let mut best = (u64::MAX, limit);
    let mut last = 0;
    for length in 1..=limit {
        edges += kernel::at(&added, length, SITE)? / 2;
        if length > 1 {
            outside -= stars(length)?;
        }
        last = edges + outside;
        if last <= best.0 {
            best = (last, length);
        }
    }
    if limit == longest && !worth(best.0, last) {
        best.1 = longest;
    }
    Ok(Some(
        lengths.iter().map(|&length| length <= best.1).collect(),
    ))
}

// For every length up to `limit`, the entries of the adjacency that columns of that length are the
// shortest to give; `None` once the clock frame expires.
fn joined(
    by_row: &sparse::Lines<ColIdx, f64>,
    by_column: &sparse::Lines<EqIdx, f64>,
    (lengths, limit): (&[usize], usize),
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<u64>>, session::InvariantError> {
    let mut added = vec![0_u64; limit + 1];
    let mut seen = vec![EqIdx::NONE; by_row.count() as usize];
    let mut line = Vec::new();
    for row in EqIdx::all().take(by_row.count() as usize) {
        *kernel::at_mut(&mut seen, row.slot(), SITE)? = row;
        line.clear();
        for (column, _) in by_row.line(row.get()).into_iter().flatten() {
            let length = kernel::at(lengths, column.slot(), SITE)?;
            if length <= limit {
                line.push((length, column));
            }
        }
        line.sort_unstable();
        let mut work = 1 + kernel::ops(line.len());
        for &(length, column) in &line {
            let mut fresh = 0;
            for (other, _) in by_column.line(column.get()).into_iter().flatten() {
                let mark = kernel::at_mut(&mut seen, other.slot(), SITE)?;
                if *mark != row {
                    *mark = row;
                    fresh += 1;
                }
            }
            *kernel::at_mut(&mut added, length, SITE)? += fresh;
            work += kernel::ops(length);
        }
        kernel::Step::Walk.charge(clock, 2 * work);
        if clock.is_frame_expired() {
            return Ok(None);
        }
    }
    Ok(Some(added))
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::graph;
    use crate::sparse;

    fn columns(lines: &[Vec<u32>]) -> sparse::Lines<EqIdx, f64> {
        sparse::Lines::from_lines(
            lines
                .iter()
                .map(|line| line.iter().map(|&row| (EqIdx::from_slot(row), 1.0))),
        )
    }

    fn clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    #[test]
    fn adjacency_joins_rows_that_share_a_kept_column() {
        let by_column = columns(&[vec![0, 1], vec![1, 2], vec![0, 3]]);
        let by_row = by_column.transposed::<ColIdx>(4);
        let graph = graph::Graph::normal(&by_row, &by_column, &[true, true, false], &mut clock())
            .unwrap()
            .unwrap();

        let neighbours = |vertex: u32| -> Vec<u32> {
            let near = graph.neighbours(EqIdx::from_slot(vertex)).unwrap();
            near.iter().map(|other| other.get()).collect()
        };

        // The last column is the fifth vertex, next to the rows it covers.
        assert_eq!(graph.vertices(), 5);
        assert_eq!(graph.edges(), 4);
        assert_eq!(neighbours(0), [1, 4]);
        assert_eq!(neighbours(1), [0, 2]);
        assert_eq!(neighbours(3), [4]);
        assert_eq!(neighbours(4), [0, 3]);
    }

    #[test]
    fn an_expired_frame_stops_the_graph_build() {
        let by_column = columns(&[vec![0, 1]]);
        let by_row = by_column.transposed::<ColIdx>(2);
        let mut clock = clock();
        let mut frame = clock.push_frame_sub_ticks(1);

        assert_eq!(
            graph::Graph::normal(&by_row, &by_column, &[true], frame.clock_mut()),
            Ok(None)
        );
        assert_eq!(
            graph::split(&by_row, &by_column, frame.clock_mut()),
            Ok(None)
        );
    }

    fn split(lines: &[Vec<u32>], rows: u32) -> Vec<bool> {
        let by_column = columns(lines);
        let by_row = by_column.transposed::<ColIdx>(rows);

        graph::split(&by_row, &by_column, &mut clock())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn linking_columns_leave_the_sparse_part_at_every_scale() {
        for rows in [40_u32, 160, 640] {
            for linking in [0_usize, 1, 2, 5] {
                let mut lines: Vec<Vec<u32>> =
                    (0..rows).map(|row| vec![row, (row + 1) % rows]).collect();
                lines.extend((0..linking).map(|_| (0..rows).collect()));
                let kept = split(&lines, rows);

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

        assert!(split(&lines, 30).iter().all(|&keep| keep));
    }

    // Twenty rows to a column either way: repeated, the cliques lie on one another; scattered, each
    // is new.
    #[test]
    fn columns_leave_for_the_edges_they_add_and_not_for_their_length() {
        const ROWS: u32 = 2_000;
        let alike: Vec<Vec<u32>> = (0..ROWS)
            .map(|column| (0..20).map(|at| column / 20 * 20 + at).collect())
            .collect();
        let scattered: Vec<Vec<u32>> = (0..ROWS)
            .map(|column| {
                let mut line: Vec<u32> = (0..20_u32)
                    .map(|at| (column * (2 * at + 1) + at * at * 37) % ROWS)
                    .collect();
                line.sort_unstable();
                line.dedup();
                line
            })
            .collect();

        assert!(split(&alike, ROWS).iter().all(|&keep| keep));
        assert!(split(&scattered, ROWS).iter().all(|&keep| !keep));
    }

    #[test]
    fn a_matrix_without_entries_has_nothing_to_leave_out() {
        assert!(split(&[], 3).is_empty());
        assert_eq!(split(&[vec![], vec![1]], 3), [true, true]);
    }
}
