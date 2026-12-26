//! Symbolic `L D Lᵀ` analysis: elimination tree, postorder, column pattern of `L`, and panels.
//!
//! A panel is a run of columns stored with one set of rows below it. A child joins its parent's
//! panel, at the price of some explicit zeros, whenever that lowers the counted steps.
//!
//! Computed once per solve; every numeric factorization reuses the pattern. [`Profile`] prices the
//! factorization first, so a caller can turn it down before anything of its size is allocated.
//!
//! # References
//!
//! - Joseph W. H. Liu (1990). The role of elimination trees in sparse factorization. SIAM Journal on Matrix Analysis and Applications 11(1):134-172.
//! - Cleve Ashcraft, Roger Grimes (1989). The influence of relaxed supernode partitions on the multifrontal method. ACM Transactions on Mathematical Software 15(4):291-309.
//! - Timothy A. Davis (2006). Direct Methods for Sparse Linear Systems. SIAM, Philadelphia.

use milp_core::clock;
use milp_core::index::Key as _;

use super::coord::{EqIdx, PermIdx};
use super::{dense, graph, kernel};
use crate::session;

const SITE: &&str = &"barrier::symbolic";
// Marks a panel without a parent.
const TOP: u32 = u32::MAX;
/// Most columns a panel may have.
pub(super) const PANEL_WIDTH: usize = 64;

/// Stored pattern of the strictly lower triangle of `L` by columns, under a postordered
/// permutation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Symbolic {
    // Position to vertex, and back.
    order: Vec<EqIdx>,
    position: Vec<PermIdx>,
    start: Vec<usize>,
    // First column of every panel, then the dimension. Columns of a panel have patterns that
    // differ only by the panel's own rows.
    panels: Vec<usize>,
    // The rows below every panel one after the other, and where those of each panel begin.
    below: Vec<PermIdx>,
    first: Vec<usize>,
    // The panel each column belongs to.
    owner: Vec<u32>,
    // The panel that eliminates the first row below each panel, or `TOP`.
    parent: Vec<u32>,
    // Steps of gathering and eliminating each panel together with all panels below it in the tree.
    work: Vec<u64>,
    operations: u64,
}

/// Column counts of `L` for a graph and an order, enough to price a factorization before any
/// pattern is stored.
#[derive(Clone, Debug)]
pub(super) struct Profile {
    order: Vec<EqIdx>,
    position: Vec<PermIdx>,
    // The parent of each position in the elimination tree, or `PermIdx::NONE` at a root.
    parent: Vec<PermIdx>,
    counts: Vec<usize>,
    operations: u64,
    steps: u64,
    panels: Vec<usize>,
    owner: Vec<u32>,
}

impl Profile {
    /// Counts the fill of `graph` under `order`, or returns `None` once the clock frame expires.
    pub(super) fn count(
        graph: &graph::Graph,
        order: &[EqIdx],
        clock: &mut clock::DetClock,
    ) -> Result<Option<Profile>, session::InvariantError> {
        let position = inverse(order)?;
        let parent = tree(graph, order, &position)?;
        let post = postorder(&parent)?;
        let order = post
            .iter()
            .map(|at| kernel::at(order, at.slot(), SITE))
            .collect::<Result<Vec<EqIdx>, _>>()?;
        let position = inverse(&order)?;
        let parent = tree(graph, &order, &position)?;
        kernel::Step::Walk.charge(clock, kernel::ops(8 * graph.edges() + 8 * order.len()));

        let mut counts = vec![0_usize; order.len()];
        let counted = walk(graph, (&order, &position), &parent, clock, |column, _| {
            *kernel::at_mut(&mut counts, column.slot(), SITE)? += 1;
            Ok(())
        })?;
        if !counted {
            return Ok(None);
        }
        let shapes = panels(&parent, &counts)?;
        let mut panels = Vec::with_capacity(shapes.len() + 1);
        let mut owner = Vec::with_capacity(counts.len());
        let mut steps = 0_u64;
        for shape in &shapes {
            steps = steps.saturating_add(shape.steps);
            owner.resize(shape.end, kernel::narrow(panels.len(), SITE)?);
            panels.push(shape.begin);
            for column in shape.begin..shape.end {
                *kernel::at_mut(&mut counts, column, SITE)? = shape.end - 1 - column + shape.below;
            }
        }
        panels.push(counts.len());
        let operations = counts.iter().fold(0_u64, |total, &count| {
            let count = kernel::ops(count);
            total.saturating_add(count.saturating_mul(count + 3) / 2 + 1)
        });

        Ok(Some(Profile {
            order,
            position,
            parent,
            counts,
            operations,
            steps,
            panels,
            owner,
        }))
    }

    /// Stored entries of `L` below its diagonal.
    pub(super) fn entries(&self) -> usize {
        self.counts.iter().sum()
    }

    /// Multiply-add estimate of one numeric factorization.
    pub(super) fn operations(&self) -> u64 {
        self.operations
    }

    /// Counted steps of one numeric factorization, but for those over the matrix itself.
    pub(super) fn steps(&self) -> u64 {
        self.steps
    }

    /// Runs of columns that are eliminated together.
    pub(super) fn panels(&self) -> usize {
        self.panels.len().saturating_sub(1)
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
            total = total
                .checked_add(count)
                .ok_or(session::InvariantError { at: SITE })?;
            start.push(total);
        }

        // The last column of a panel has all of the rows below it, and no others.
        let mut below = vec![Vec::new(); self.panels()];
        let vertices = (self.order.as_slice(), self.position.as_slice());
        let filled = walk(graph, vertices, &self.parent, clock, |column, row| {
            let owner = kernel::at(&self.owner, column.slot(), SITE)? as usize;
            if kernel::at(&self.panels, owner + 1, SITE)? == column.slot() + 1 {
                kernel::at_mut(&mut below, owner, SITE)?.push(row);
            }
            Ok(())
        })?;
        if !filled {
            return Ok(None);
        }
        let mut first = Vec::with_capacity(self.panels.len());
        let mut rows = 0;
        first.push(rows);
        for (&end, below) in self.panels.iter().skip(1).zip(&below) {
            if below.len() != kernel::at(&self.counts, end - 1, SITE)? {
                return Err(session::InvariantError { at: SITE });
            }
            rows += below.len();
            first.push(rows);
        }

        let (parent, work) = self.collapse(&below)?;

        Ok(Some(Symbolic {
            parent,
            work,
            panels: self.panels.clone(),
            owner: self.owner.clone(),
            order: self.order.clone(),
            position: self.position.clone(),
            start,
            below: below.concat(),
            first,
            operations: self.operations,
        }))
    }

    // The elimination tree over panels with the rows `below` each, and the steps of every subtree.
    // An update counts for the panel it lands on, which is the one that makes it.
    fn collapse(
        &self,
        below: &[Vec<PermIdx>],
    ) -> Result<(Vec<u32>, Vec<u64>), session::InvariantError> {
        let mut parent = Vec::with_capacity(below.len());
        let mut work = vec![0_u64; below.len()];
        for (panel, (bounds, rows)) in self.panels.windows(2).zip(below).enumerate() {
            let &[begin, end] = bounds else {
                return Err(session::InvariantError { at: SITE });
            };
            let width = end - begin;
            let own = kernel::at_mut(&mut work, panel, SITE)?;
            *own = own.saturating_add(dense::own_steps(width, rows.len()));

            let mut rest = rows.as_slice();
            let mut above = TOP;
            while let Some(&row) = rest.first() {
                let target = kernel::at(&self.owner, row.slot(), SITE)?;
                let last = kernel::at(&self.panels, target as usize + 1, SITE)?;
                let inside = rest.partition_point(|row| row.slot() < last);
                let landed = kernel::at_mut(&mut work, target as usize, SITE)?;
                *landed = landed.saturating_add(dense::update_steps(width, rest.len(), inside));
                rest = kernel::span(rest, inside, rest.len(), SITE)?;
                above = above.min(target);
            }
            parent.push(above);
        }

        // Every panel follows the ones below it.
        for (panel, &above) in parent.iter().enumerate() {
            if above != TOP {
                let below = kernel::at(&work, panel, SITE)?;
                let above = kernel::at_mut(&mut work, above as usize, SITE)?;
                *above = above.saturating_add(below);
            }
        }
        Ok((parent, work))
    }
}

impl Symbolic {
    pub(super) fn dimension(&self) -> usize {
        self.order.len()
    }

    pub(super) fn entries(&self) -> usize {
        self.start.last().copied().unwrap_or(0)
    }

    /// Multiply-add estimate of one numeric factorization.
    pub(super) fn operations(&self) -> u64 {
        self.operations
    }

    /// The vertex at each position.
    pub(super) fn order(&self) -> &[EqIdx] {
        &self.order
    }

    /// The position of each vertex.
    pub(super) fn position(&self) -> &[PermIdx] {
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
    pub(super) fn owner(&self, column: PermIdx) -> Result<u32, session::InvariantError> {
        kernel::at(&self.owner, column.slot(), SITE)
    }

    /// The rows below `panel`, ascending. They are the last ones of each of its columns.
    pub(super) fn below(&self, panel: usize) -> Result<&[PermIdx], session::InvariantError> {
        let begin = kernel::at(&self.first, panel, SITE)?;
        let end = kernel::at(&self.first, panel + 1, SITE)?;

        kernel::span(&self.below, begin, end, SITE)
    }

    /// The panel above `panel` in the elimination tree, or `None` at a root.
    pub(super) fn parent(&self, panel: usize) -> Result<Option<usize>, session::InvariantError> {
        let parent = kernel::at(&self.parent, panel, SITE)?;

        Ok((parent != TOP).then_some(parent as usize))
    }

    /// Steps of factoring each panel together with all panels below it.
    pub(super) fn work(&self) -> &[u64] {
        &self.work
    }
}

fn inverse(order: &[EqIdx]) -> Result<Vec<PermIdx>, session::InvariantError> {
    let mut position = vec![PermIdx::NONE; order.len()];
    for (at, vertex) in PermIdx::all().zip(order) {
        *kernel::at_mut(&mut position, vertex.slot(), SITE)? = at;
    }
    Ok(position)
}

// Columns `begin..end` with `below` further rows, and what eliminating them counts.
#[derive(Clone, Copy, Debug)]
struct Shape {
    begin: usize,
    end: usize,
    below: usize,
    steps: u64,
}

impl Shape {
    fn new(begin: usize, end: usize, below: usize) -> Shape {
        Shape {
            begin,
            end,
            below,
            steps: dense::elimination_steps(end - begin, below),
        }
    }
}

/// Steps of going one way through a factor with `entries` entries in `panels` panels. Beginning a
/// panel takes as long as a run of its entries.
pub(super) fn sweep(entries: usize, panels: usize) -> u64 {
    const START: u64 = 16;

    kernel::ops(entries).saturating_add(START.saturating_mul(kernel::ops(panels)))
}

// A column first joins the panel before it when that ends in its child and has only one more row,
// which is this column. Then a finished panel takes in the one before it, if that ends in a child
// of its first column, as long as this lowers the steps. No panel outgrows the cache.
fn panels(parent: &[PermIdx], counts: &[usize]) -> Result<Vec<Shape>, session::InvariantError> {
    let child = |last: usize, of: usize| -> Result<bool, session::InvariantError> {
        Ok(kernel::at(parent, last, SITE)?.slot() == of)
    };
    let mut shapes: Vec<Shape> = Vec::new();
    let mut begin = 0;
    for end in 1..=parent.len() {
        let below = kernel::at(counts, end - 1, SITE)?;
        if end < parent.len()
            && end - begin < PANEL_WIDTH
            && child(end - 1, end)?
            && below == kernel::at(counts, end, SITE)? + 1
        {
            continue;
        }
        let mut shape = Shape::new(begin, end, below);
        while let Some(before) = shapes.last()
            && end - before.begin <= PANEL_WIDTH
            && child(before.end - 1, shape.begin)?
        {
            let joined = Shape::new(before.begin, end, below);
            if joined.steps >= before.steps.saturating_add(shape.steps) {
                break;
            }
            shape = joined;
            shapes.pop();
        }
        shapes.push(shape);
        begin = end;
    }
    Ok(shapes)
}

// Parent of each position in the elimination tree, with path-compressed ancestor links.
fn tree(
    graph: &graph::Graph,
    order: &[EqIdx],
    position: &[PermIdx],
) -> Result<Vec<PermIdx>, session::InvariantError> {
    let mut parent = vec![PermIdx::NONE; order.len()];
    let mut ancestor = vec![PermIdx::NONE; order.len()];
    for (row, &vertex) in PermIdx::all().zip(order) {
        for neighbour in graph.neighbours(vertex)? {
            let mut at = kernel::at(position, neighbour.slot(), SITE)?;
            while at < row {
                let above = kernel::at_mut(&mut ancestor, at.slot(), SITE)?;
                let next = std::mem::replace(above, row);
                if next == PermIdx::NONE {
                    *kernel::at_mut(&mut parent, at.slot(), SITE)? = row;
                }
                at = next;
            }
        }
    }
    Ok(parent)
}

fn postorder(parent: &[PermIdx]) -> Result<Vec<PermIdx>, session::InvariantError> {
    let mut child = vec![PermIdx::NONE; parent.len()];
    let mut sibling = vec![PermIdx::NONE; parent.len()];
    let mut roots = Vec::new();
    for at in (0..kernel::narrow(parent.len(), SITE)?).rev() {
        let at = PermIdx::from_slot(at);
        let above = kernel::at(parent, at.slot(), SITE)?;
        if above == PermIdx::NONE {
            roots.push(at);
        } else {
            let head = kernel::at_mut(&mut child, above.slot(), SITE)?;
            *kernel::at_mut(&mut sibling, at.slot(), SITE)? = std::mem::replace(head, at);
        }
    }

    // `roots` holds the last root first, so popping visits them in ascending order.
    let mut order = Vec::with_capacity(parent.len());
    while let Some(&at) = roots.last() {
        let below = std::mem::replace(kernel::at_mut(&mut child, at.slot(), SITE)?, PermIdx::NONE);
        if below != PermIdx::NONE {
            roots.push(below);
            continue;
        }
        order.push(at);
        roots.pop();
        let beside = kernel::at(&sibling, at.slot(), SITE)?;
        if beside != PermIdx::NONE {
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
    (order, position): (&[EqIdx], &[PermIdx]),
    parent: &[PermIdx],
    clock: &mut clock::DetClock,
    mut visit: impl FnMut(PermIdx, PermIdx) -> Result<(), session::InvariantError>,
) -> Result<bool, session::InvariantError> {
    let mut seen = vec![PermIdx::NONE; order.len()];
    for (row, &vertex) in PermIdx::all().zip(order) {
        *kernel::at_mut(&mut seen, row.slot(), SITE)? = row;
        let mut work = 1;
        for neighbour in graph.neighbours(vertex)? {
            let mut at = kernel::at(position, neighbour.slot(), SITE)?;
            work += 1;
            while at < row {
                let mark = kernel::at_mut(&mut seen, at.slot(), SITE)?;
                if *mark == row {
                    break;
                }
                *mark = row;
                visit(at, row)?;
                work += 1;
                at = kernel::at(parent, at.slot(), SITE)?;
            }
        }
        kernel::Step::Walk.charge(clock, work);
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

    use crate::barrier::coord::{ColIdx, EqIdx, PermIdx};
    use crate::barrier::{dense, fixture, graph, kernel, symbolic};
    use crate::sparse;

    fn graph(rows: u32, cliques: &[Vec<u32>]) -> graph::Graph {
        let by_column: sparse::Lines<EqIdx, f64> =
            sparse::Lines::from_lines(cliques.iter().map(|clique| {
                let rows: BTreeSet<u32> = clique.iter().copied().collect();
                rows.into_iter().map(|row| (EqIdx::from_slot(row), 1.0))
            }));
        let kept = vec![true; cliques.len()];

        graph::Graph::normal(
            &by_column.transposed::<ColIdx>(rows),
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
            .zip(PermIdx::all())
            .map(|(&vertex, at)| {
                let near = graph.neighbours(vertex).unwrap().iter();
                near.map(|other| kernel::at(position, other.slot(), &"position").unwrap())
                    .filter(|&other| other > at)
                    .map(PermIdx::get)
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

    fn column(symbolic: &symbolic::Symbolic, at: usize) -> Vec<u32> {
        let panel = symbolic.owner(PermIdx::from_slot(at as u32)).unwrap() as usize;
        let end = *symbolic.panels().get(panel + 1).unwrap() as u32;
        let mut rows: Vec<u32> = (at as u32 + 1..end).collect();
        rows.extend(symbolic.below(panel).unwrap().iter().map(|row| row.get()));
        let (begin, end) = symbolic.bounds(at).unwrap();
        assert_eq!(rows.len(), end - begin);

        rows
    }

    #[test]
    fn a_clique_is_cut_into_panels_of_bounded_width() {
        let everyone = graph(150, &[(0..150).collect()]);
        let order = fixture::natural(150);
        let symbolic = fixture::symbolic(&everyone, &order, &mut fixture::clock());

        assert_eq!(symbolic.panels(), &[0, 64, 128, 150]);
        assert_eq!(symbolic.entries(), 150 * 149 / 2);
    }

    // Neither stage reads what a frame has left, only that it expired.
    #[test]
    fn a_frame_stops_the_analysis_but_never_steers_it() {
        let everyone = graph(1800, &[(0..1800).collect()]);
        let order = fixture::natural(1800);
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
        fn the_pattern_holds_all_that_elimination_fills_in_panels_that_pay(
            cliques in prop::collection::vec(prop::collection::vec(0_u32..30, 1..5), 0..40),
            order in Just(fixture::natural(30)).prop_shuffle(),
        ) {
            let graph = graph(30, &cliques);
            let mut clock = fixture::clock();
            let profile = symbolic::Profile::count(&graph, &order, &mut clock).unwrap().unwrap();
            let symbolic = profile.fill(&graph, &mut clock).unwrap().unwrap();
            prop_assert_eq!(symbolic.entries(), profile.entries());

            let eliminated = eliminated(&graph, &symbolic);
            for (at, rows) in eliminated.iter().enumerate() {
                let stored = column(&symbolic, at);
                prop_assert!(stored.is_sorted_by(|a, b| a < b));
                prop_assert!(rows.iter().all(|row| stored.binary_search(row).is_ok()));
                // The last column of a panel has no zeros.
                if symbolic.panels().contains(&(at + 1)) {
                    prop_assert_eq!(stored, rows.as_slice());
                }
            }

            // The panels of the tree are above one another in the matrix, and all steps are in it.
            let mut total = 0;
            for (panel, &work) in symbolic.work().iter().enumerate() {
                let last = *symbolic.panels().get(panel + 1).unwrap() - 1;
                let above = column(&symbolic, last).first().copied();
                let above = above.map(|row| symbolic.owner(PermIdx::from_slot(row)).unwrap() as usize);
                prop_assert_eq!(symbolic.parent(panel).unwrap(), above);
                total += if above.is_none() { work } else { 0 };
            }
            prop_assert_eq!(total, profile.steps());

            // Within a panel each column has the next one's rows and that column itself.
            for at in (1..30).filter(|at| !symbolic.panels().contains(at)) {
                let before = column(&symbolic, at - 1);
                let (next, rest) = before.split_first().unwrap();
                prop_assert_eq!(*next as usize, at);
                prop_assert_eq!(rest, column(&symbolic, at));
            }

            // Zeros are only stored where they save steps over single columns, and a pass takes
            // up at most its width in columns.
            let single: u64 = eliminated
                .iter()
                .map(|rows| dense::elimination_steps(1, rows.len()))
                .sum();
            prop_assert!(profile.steps() <= single);
            let needed: usize = eliminated
                .iter()
                .map(|rows| rows.len() * (rows.len() + 3) / 2 + 1)
                .sum();
            prop_assert!(
                dense::least_price(needed as u64) <= kernel::Step::Factor.price(profile.steps())
            );
        }
    }
}
