//! Symbolic `L D Lᵀ` analysis: elimination tree, postorder, column pattern of `L`, and panels.
//!
//! Computed once per solve; every numeric factorization reuses the pattern. [`Profile`] prices the
//! factorization first, so a caller can turn it down before anything of its size is allocated.
//!
//! # References
//!
//! - Joseph W. H. Liu (1990). The role of elimination trees in sparse factorization. SIAM Journal on Matrix Analysis and Applications 11(1):134-172.
//! - Timothy A. Davis (2006). Direct Methods for Sparse Linear Systems. SIAM, Philadelphia.

use milp_core::clock;

use super::{graph, kernel};
use crate::session;

const SITE: &str = "barrier::symbolic";
const ROOT: u32 = u32::MAX;
const PANEL_WIDTH: usize = 64;

/// Pattern of the strictly lower triangle of `L` by columns, under a postordered permutation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Symbolic {
    // Position to vertex, and back.
    order: Vec<u32>,
    position: Vec<u32>,
    start: Vec<usize>,
    index: Vec<u32>,
    // First column of every panel, then the dimension. Columns of a panel have patterns that
    // differ only by the panel's own rows.
    panels: Vec<usize>,
    // The panel each column belongs to.
    owner: Vec<u32>,
    operations: u64,
}

/// Column counts of `L` for a graph and an order, enough to price a factorization before any
/// pattern is stored.
#[derive(Clone, Debug)]
pub(super) struct Profile {
    order: Vec<u32>,
    position: Vec<u32>,
    parent: Vec<u32>,
    counts: Vec<usize>,
    operations: u64,
}

impl Profile {
    /// Counts the fill of `graph` under `order`, or returns `None` once the clock frame expires.
    pub(super) fn count(
        graph: &graph::Graph,
        order: &[u32],
        clock: &mut clock::DetClock,
    ) -> Result<Option<Profile>, session::InvariantError> {
        let position = inverse(order)?;
        let parent = tree(graph, order, &position)?;
        let post = postorder(&parent)?;
        let order = post
            .iter()
            .map(|&at| kernel::at(order, at as usize, SITE))
            .collect::<Result<Vec<u32>, _>>()?;
        let position = inverse(&order)?;
        let parent = tree(graph, &order, &position)?;
        kernel::Step::Setup.charge(clock, kernel::ops(8 * graph.edges() + 8 * order.len()));

        let mut counts = vec![0_usize; order.len()];
        let counted = walk(graph, (&order, &position), &parent, clock, |column, _| {
            *kernel::at_mut(&mut counts, column as usize, SITE)? += 1;
            Ok(())
        })?;
        let operations = counts.iter().fold(0_u64, |total, &count| {
            let count = kernel::ops(count);
            total.saturating_add(count.saturating_mul(count + 3) / 2 + 1)
        });

        Ok(counted.then_some(Profile {
            order,
            position,
            parent,
            counts,
            operations,
        }))
    }

    /// Entries of `L` below its diagonal.
    pub(super) fn entries(&self) -> usize {
        self.counts.iter().sum()
    }

    /// Multiply-add estimate of one numeric factorization.
    pub(super) fn operations(&self) -> u64 {
        self.operations
    }

    /// Stores the pattern of `graph`, or returns `None` once the clock frame expires.
    pub(super) fn fill(
        &self,
        graph: &graph::Graph,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Symbolic>, session::InvariantError> {
        let mut start = Vec::with_capacity(self.order.len() + 1);
        let mut total = 0_usize;
        start.push(0);
        for &count in &self.counts {
            total += count;
            start.push(total);
        }

        let mut next = start.clone();
        let mut index = vec![0_u32; total];
        let vertices = (self.order.as_slice(), self.position.as_slice());
        let filled = walk(graph, vertices, &self.parent, clock, |column, row| {
            let slot = kernel::at_mut(&mut next, column as usize, SITE)?;
            *kernel::at_mut(&mut index, *slot, SITE)? = row;
            *slot += 1;
            Ok(())
        })?;
        let (panels, owner) = panels(&self.parent, &self.counts)?;

        Ok(filled.then_some(Symbolic {
            panels,
            owner,
            order: self.order.clone(),
            position: self.position.clone(),
            start,
            index,
            operations: self.operations,
        }))
    }
}

impl Symbolic {
    pub(super) fn dimension(&self) -> usize {
        self.order.len()
    }

    pub(super) fn entries(&self) -> usize {
        self.index.len()
    }

    /// Multiply-add estimate of one numeric factorization.
    pub(super) fn operations(&self) -> u64 {
        self.operations
    }

    pub(super) fn order(&self) -> &[u32] {
        &self.order
    }

    pub(super) fn position(&self) -> &[u32] {
        &self.position
    }

    pub(super) fn bounds(&self, column: usize) -> Result<(usize, usize), session::InvariantError> {
        Ok((
            kernel::at(&self.start, column, SITE)?,
            kernel::at(&self.start, column + 1, SITE)?,
        ))
    }

    /// First column of every panel, then the dimension.
    pub(super) fn panels(&self) -> &[usize] {
        &self.panels
    }

    /// The panel `column` belongs to.
    pub(super) fn owner(&self, column: usize) -> Result<u32, session::InvariantError> {
        kernel::at(&self.owner, column, SITE)
    }

    pub(super) fn index(&self) -> &[u32] {
        &self.index
    }
}

fn inverse(order: &[u32]) -> Result<Vec<u32>, session::InvariantError> {
    let mut position = vec![0_u32; order.len()];
    for (at, &vertex) in (0_u32..).zip(order) {
        *kernel::at_mut(&mut position, vertex as usize, SITE)? = at;
    }
    Ok(position)
}

// A column joins the panel of the one before it when that one is its child and has only one more
// row, which is this column. Long runs are cut so that a panel stays in cache.
fn panels(
    parent: &[u32],
    counts: &[usize],
) -> Result<(Vec<usize>, Vec<u32>), session::InvariantError> {
    let mut starts = Vec::new();
    let mut owner = Vec::with_capacity(parent.len());
    let mut width = 0;
    let mut before = None;
    for (at, (&above, &count)) in (0_u32..).zip(parent.iter().zip(counts)) {
        if before != Some((at, count + 1)) || width == PANEL_WIDTH {
            starts.push(at as usize);
            width = 0;
        }
        width += 1;
        owner.push(kernel::narrow(starts.len() - 1, SITE)?);
        before = Some((above, count));
    }
    starts.push(parent.len());
    Ok((starts, owner))
}

// Parent of each position in the elimination tree, with path-compressed ancestor links.
fn tree(
    graph: &graph::Graph,
    order: &[u32],
    position: &[u32],
) -> Result<Vec<u32>, session::InvariantError> {
    let mut parent = vec![ROOT; order.len()];
    let mut ancestor = vec![ROOT; order.len()];
    for (row, &vertex) in (0_u32..).zip(order) {
        for &neighbour in graph.neighbours(vertex)? {
            let mut at = kernel::at(position, neighbour as usize, SITE)?;
            while at < row {
                let above = kernel::at_mut(&mut ancestor, at as usize, SITE)?;
                let next = std::mem::replace(above, row);
                if next == ROOT {
                    *kernel::at_mut(&mut parent, at as usize, SITE)? = row;
                }
                at = next;
            }
        }
    }
    Ok(parent)
}

fn postorder(parent: &[u32]) -> Result<Vec<u32>, session::InvariantError> {
    let mut child = vec![ROOT; parent.len()];
    let mut sibling = vec![ROOT; parent.len()];
    let mut roots = Vec::new();
    for at in (0..kernel::narrow(parent.len(), SITE)?).rev() {
        let above = kernel::at(parent, at as usize, SITE)?;
        if above == ROOT {
            roots.push(at);
        } else {
            let head = kernel::at_mut(&mut child, above as usize, SITE)?;
            *kernel::at_mut(&mut sibling, at as usize, SITE)? = std::mem::replace(head, at);
        }
    }

    // `roots` holds the last root first, so popping visits them in ascending order.
    let mut order = Vec::with_capacity(parent.len());
    while let Some(&at) = roots.last() {
        let below = std::mem::replace(kernel::at_mut(&mut child, at as usize, SITE)?, ROOT);
        if below != ROOT {
            roots.push(below);
            continue;
        }
        order.push(at);
        roots.pop();
        let beside = kernel::at(&sibling, at as usize, SITE)?;
        if beside != ROOT {
            roots.push(beside);
        }
    }
    Ok(order)
}

// Visits every entry of the strict lower triangle of `L` as `(column, row)` with rows ascending,
// climbing the tree from each neighbour until a position already seen for the row. Returns
// `false` once the clock frame expires.
fn walk(
    graph: &graph::Graph,
    (order, position): (&[u32], &[u32]),
    parent: &[u32],
    clock: &mut clock::DetClock,
    mut visit: impl FnMut(u32, u32) -> Result<(), session::InvariantError>,
) -> Result<bool, session::InvariantError> {
    let mut seen = vec![ROOT; order.len()];
    for (row, &vertex) in (0_u32..).zip(order) {
        *kernel::at_mut(&mut seen, row as usize, SITE)? = row;
        let mut work = 1;
        for &neighbour in graph.neighbours(vertex)? {
            let mut at = kernel::at(position, neighbour as usize, SITE)?;
            work += 1;
            while at < row {
                let mark = kernel::at_mut(&mut seen, at as usize, SITE)?;
                if *mark == row {
                    break;
                }
                *mark = row;
                visit(at, row)?;
                work += 1;
                at = kernel::at(parent, at as usize, SITE)?;
            }
        }
        kernel::Step::Setup.charge(clock, work);
        if clock.is_frame_expired() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use milp_core::index::Key as _;

    use crate::barrier::{fixture, graph, kernel, symbolic};
    use crate::{slot, sparse};

    fn graph(rows: u32, cliques: &[Vec<u32>]) -> graph::Graph {
        let by_column: sparse::Lines<slot::Row, f64> =
            sparse::Lines::from_lines(cliques.iter().map(|clique| {
                let rows: BTreeSet<u32> = clique.iter().copied().collect();
                rows.into_iter().map(|row| (slot::Row::from_slot(row), 1.0))
            }));
        let kept = vec![true; cliques.len()];

        graph::Graph::normal(
            &by_column.transposed::<slot::Var>(rows),
            &by_column,
            &kept,
            &mut fixture::clock(),
        )
        .unwrap()
        .unwrap()
    }

    // Rows below the diagonal of every column, by eliminating vertices one at a time.
    fn eliminated(graph: &graph::Graph, symbolic: &symbolic::Symbolic) -> Vec<Vec<u32>> {
        let position = symbolic.position();
        let mut pattern: Vec<BTreeSet<u32>> = symbolic
            .order()
            .iter()
            .zip(0_u32..)
            .map(|(&vertex, at)| {
                let near = graph.neighbours(vertex).unwrap().iter();
                near.map(|&other| kernel::at(position, other as usize, "position").unwrap())
                    .filter(|&other| other > at)
                    .collect()
            })
            .collect();
        for at in 0..pattern.len() {
            let own = pattern.get(at).unwrap().clone();
            for &row in &own {
                let filled = pattern.get_mut(row as usize).unwrap();
                filled.extend(own.range(row + 1..));
            }
        }

        pattern
            .into_iter()
            .map(|rows| rows.into_iter().collect())
            .collect()
    }

    fn column(symbolic: &symbolic::Symbolic, at: usize) -> &[u32] {
        let (begin, end) = symbolic.bounds(at).unwrap();

        kernel::span(symbolic.index(), begin, end, "index").unwrap()
    }

    #[test]
    fn a_clique_is_cut_into_panels_of_bounded_width() {
        let everyone = graph(150, &[(0..150).collect()]);
        let order: Vec<u32> = (0..150).collect();
        let symbolic = fixture::symbolic(&everyone, &order, &mut fixture::clock());

        assert_eq!(symbolic.panels(), &[0, 64, 128, 150]);
        assert_eq!(symbolic.entries(), 150 * 149 / 2);
    }

    // Neither stage reads what a frame has left, only that it expired.
    #[test]
    fn a_frame_stops_the_analysis_but_never_steers_it() {
        let everyone = graph(1800, &[(0..1800).collect()]);
        let order: Vec<u32> = (0..1800).collect();
        let analyse = |budget: Option<u64>, stop: u64| {
            let mut clock = fixture::clock();
            let mut frame = match budget {
                Some(budget) => clock.push_bounded_frame_sub_ticks(budget, Some(stop)),
                None => clock.push_stop_frame_sub_ticks(stop),
            };
            let clock = frame.clock_mut();
            let profile = symbolic::Profile::count(&everyone, &order, clock).unwrap()?;
            let symbolic = profile.fill(&everyone, clock).unwrap()?;
            Some((symbolic, clock.spent_sub_ticks()))
        };
        let (symbolic, spent) = analyse(None, u64::MAX).unwrap();
        let mut price = fixture::clock();
        kernel::Step::Factor.charge(&mut price, symbolic.operations() / 4);
        assert!(spent < price.spent_sub_ticks(), "{spent}");

        assert_eq!(
            analyse(Some(spent + 1), u64::MAX),
            Some((symbolic, spent)),
            "a budget far below one factorization"
        );
        assert_eq!(analyse(None, spent / 2), None);
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        #[test]
        fn the_pattern_is_what_elimination_fills(
            cliques in prop::collection::vec(prop::collection::vec(0_u32..30, 1..5), 0..40),
            order in Just((0_u32..30).collect::<Vec<u32>>()).prop_shuffle(),
        ) {
            let graph = graph(30, &cliques);
            let symbolic = fixture::symbolic(&graph, &order, &mut fixture::clock());
            for (at, rows) in eliminated(&graph, &symbolic).iter().enumerate() {
                prop_assert_eq!(column(&symbolic, at), rows.as_slice());
            }

            // Within a panel each column has the next one's rows and that column itself.
            for at in (1..30).filter(|at| !symbolic.panels().contains(at)) {
                let (next, rest) = column(&symbolic, at - 1).split_first().unwrap();
                prop_assert_eq!(*next as usize, at);
                prop_assert_eq!(rest, column(&symbolic, at));
            }
        }
    }
}
