//! Deterministic approximate minimum degree ordering on a quotient graph.
//!
//! Pivots are picked by `(approximate external degree, vertex)`, so equal degrees always resolve
//! to the lowest vertex. Indistinguishable vertices merge into one supervariable, vertices left
//! with no external neighbour are eliminated with the pivot, and an element whose vertices all lie
//! in the new one is absorbed into it.
//!
//! # References
//!
//! - Patrick R. Amestoy, Timothy A. Davis, Iain S. Duff (1996). An approximate minimum degree ordering algorithm. SIAM Journal on Matrix Analysis and Applications 17(4):886-905.

use std::collections::BTreeSet;

use milp_core::clock;

use super::{graph, kernel};
use crate::session;

const SITE: &str = "barrier::order";

/// Computes an elimination order of `graph` (position to vertex), or `None` once the clock frame
/// expires.
pub(super) fn minimum_degree(
    graph: &graph::Graph,
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<u32>>, session::InvariantError> {
    let mut quotient = Quotient::new(graph)?;
    let mut pivots = Vec::new();
    let mut remaining = graph.vertices();

    clock.record(
        clock::CounterFamily::Factorisation,
        kernel::ops(2 * graph.edges()) + u64::from(remaining),
    );
    while let Some((_, pivot)) = quotient.queue.pop_first() {
        pivots.push(pivot);
        quotient.work = 0;
        remaining -= quotient.eliminate(pivot, remaining)?;
        clock.record(clock::CounterFamily::Factorisation, quotient.work);
        if clock.is_frame_expired() {
            return Ok(None);
        }
    }
    quotient.expand(&pivots).map(Some)
}

/// Quotient graph: each live vertex sees plain neighbours and elements (eliminated pivots).
struct Quotient {
    vertices: Vec<Vec<u32>>,
    elements: Vec<Vec<u32>>,
    // The live vertices of each element, and their total size; an absorbed element weighs 0.
    members: Vec<Vec<u32>>,
    weight: Vec<u32>,
    // How many original vertices each supervariable stands for; 0 once merged or eliminated.
    size: Vec<u32>,
    degree: Vec<u32>,
    merged: Vec<Vec<u32>>,
    queue: BTreeSet<(u32, u32)>,
    marks: Marks,
    work: u64,
}

/// Stamped scratch: a slot counts as marked only while it holds the current stamp.
struct Marks {
    vertex: Vec<u64>,
    element: Vec<u64>,
    // Size of an element outside the pivot's vertices, valid while its mark is current.
    outside: Vec<u32>,
    stamp: u64,
}

impl Quotient {
    fn new(graph: &graph::Graph) -> Result<Quotient, session::InvariantError> {
        let count = graph.vertices() as usize;
        let mut vertices = Vec::with_capacity(count);
        let mut degree = Vec::with_capacity(count);
        let mut queue = BTreeSet::new();
        for vertex in 0..graph.vertices() {
            let line = graph.neighbours(vertex)?.to_vec();
            let length = kernel::narrow(line.len(), SITE)?;
            degree.push(length);
            queue.insert((length, vertex));
            vertices.push(line);
        }

        Ok(Quotient {
            vertices,
            elements: vec![Vec::new(); count],
            members: vec![Vec::new(); count],
            weight: vec![0; count],
            size: vec![1; count],
            degree,
            merged: vec![Vec::new(); count],
            queue,
            marks: Marks {
                vertex: vec![0; count],
                element: vec![0; count],
                outside: vec![0; count],
                stamp: 0,
            },
            work: 0,
        })
    }

    // Eliminates `pivot`, already off the queue, and returns how many original vertices went.
    fn eliminate(&mut self, pivot: u32, remaining: u32) -> Result<u32, session::InvariantError> {
        let mut members = self.form_element(pivot)?;
        self.measure_overlaps(&members)?;

        let mut gone = kernel::at(&self.size, pivot as usize, SITE)?;
        *kernel::at_mut(&mut self.size, pivot as usize, SITE)? = 0;

        let mut keys = Vec::with_capacity(members.len());
        for &vertex in &members {
            match self.refresh(pivot, vertex)? {
                Some(key) => keys.push((key, vertex)),
                None => {
                    gone += kernel::at(&self.size, vertex as usize, SITE)?;
                    self.absorb(pivot, vertex)?;
                }
            }
        }
        self.merge_twins(&mut keys)?;

        members.retain(|&vertex| self.size.get(vertex as usize).is_some_and(|&size| size > 0));
        let weight = self.total_size(&members)?;
        for &vertex in &members {
            let slot = vertex as usize;
            let own = kernel::at(&self.size, slot, SITE)?;
            let degree = kernel::at(&self.degree, slot, SITE)?
                .saturating_add(weight.saturating_sub(own))
                .min(remaining.saturating_sub(gone).saturating_sub(own));
            *kernel::at_mut(&mut self.degree, slot, SITE)? = degree;
            self.queue.insert((degree, vertex));
        }
        *kernel::at_mut(&mut self.weight, pivot as usize, SITE)? = weight;
        *kernel::at_mut(&mut self.members, pivot as usize, SITE)? = members;
        Ok(gone)
    }

    // Gathers the live neighbours of `pivot` through vertices and elements, absorbing the
    // elements, and marks them with a fresh stamp.
    fn form_element(&mut self, pivot: u32) -> Result<Vec<u32>, session::InvariantError> {
        self.marks.stamp += 1;
        *kernel::at_mut(&mut self.marks.vertex, pivot as usize, SITE)? = self.marks.stamp;
        let mut members = Vec::new();
        let direct = std::mem::take(kernel::at_mut(&mut self.vertices, pivot as usize, SITE)?);
        self.gather(&direct, &mut members)?;
        let elements = std::mem::take(kernel::at_mut(&mut self.elements, pivot as usize, SITE)?);
        for element in elements {
            let weight = kernel::at_mut(&mut self.weight, element as usize, SITE)?;
            if *weight == 0 {
                continue;
            }
            *weight = 0;
            let inner = std::mem::take(kernel::at_mut(&mut self.members, element as usize, SITE)?);
            self.gather(&inner, &mut members)?;
        }
        Ok(members)
    }

    fn gather(
        &mut self,
        from: &[u32],
        members: &mut Vec<u32>,
    ) -> Result<(), session::InvariantError> {
        self.work += kernel::ops(from.len());
        for &vertex in from {
            let mark = kernel::at_mut(&mut self.marks.vertex, vertex as usize, SITE)?;
            if *mark == self.marks.stamp || kernel::at(&self.size, vertex as usize, SITE)? == 0 {
                continue;
            }
            *mark = self.marks.stamp;
            members.push(vertex);
        }
        Ok(())
    }

    // For every element touching the new one, the size of its part outside the new one.
    fn measure_overlaps(&mut self, members: &[u32]) -> Result<(), session::InvariantError> {
        for &vertex in members {
            let slot = vertex as usize;
            let size = kernel::at(&self.size, slot, SITE)?;
            let degree = kernel::at(&self.degree, slot, SITE)?;
            self.queue.remove(&(degree, vertex));
            for &element in self
                .elements
                .get(slot)
                .ok_or(session::InvariantError { at: SITE })?
            {
                self.work += 1;
                let mark = kernel::at_mut(&mut self.marks.element, element as usize, SITE)?;
                let outside = kernel::at_mut(&mut self.marks.outside, element as usize, SITE)?;
                if *mark != self.marks.stamp {
                    *mark = self.marks.stamp;
                    *outside = kernel::at(&self.weight, element as usize, SITE)?;
                }
                *outside = outside.saturating_sub(size);
            }
        }
        Ok(())
    }

    // Prunes the lists of `vertex` against the new element and stores its degree outside that
    // element. Returns its twin-detection key, or `None` when nothing outside is left.
    fn refresh(&mut self, pivot: u32, vertex: u32) -> Result<Option<u64>, session::InvariantError> {
        let slot = vertex as usize;
        let mut external = 0_u32;
        let mut key = u64::from(pivot);

        let mut elements = std::mem::take(kernel::at_mut(&mut self.elements, slot, SITE)?);
        self.work += kernel::ops(elements.len());
        let mut live = 0;
        for index in 0..elements.len() {
            let element = kernel::at(&elements, index, SITE)?;
            let outside = kernel::at(&self.marks.outside, element as usize, SITE)?;
            let weight = kernel::at_mut(&mut self.weight, element as usize, SITE)?;
            if *weight == 0 {
                continue;
            }
            if outside == 0 {
                *weight = 0;
                *kernel::at_mut(&mut self.members, element as usize, SITE)? = Vec::new();
                continue;
            }
            external = external.saturating_add(outside);
            key = key.wrapping_add(u64::from(element));
            *kernel::at_mut(&mut elements, live, SITE)? = element;
            live += 1;
        }
        elements.truncate(live);
        elements.push(pivot);
        *kernel::at_mut(&mut self.elements, slot, SITE)? = elements;

        let mut vertices = std::mem::take(kernel::at_mut(&mut self.vertices, slot, SITE)?);
        self.work += kernel::ops(vertices.len());
        let mut live = 0;
        for index in 0..vertices.len() {
            let other = kernel::at(&vertices, index, SITE)?;
            let size = kernel::at(&self.size, other as usize, SITE)?;
            let inside = kernel::at(&self.marks.vertex, other as usize, SITE)? == self.marks.stamp;
            if size == 0 || inside {
                continue;
            }
            external = external.saturating_add(size);
            key = key.wrapping_add(u64::from(other));
            *kernel::at_mut(&mut vertices, live, SITE)? = other;
            live += 1;
        }
        vertices.truncate(live);
        *kernel::at_mut(&mut self.vertices, slot, SITE)? = vertices;

        if external == 0 {
            return Ok(None);
        }
        // Elements may overlap outside the new one, so the previous degree can be the tighter bound.
        let degree = kernel::at_mut(&mut self.degree, slot, SITE)?;
        *degree = external.min(*degree);
        Ok(Some(key))
    }

    // Merges vertices with equal keys whose lists agree; the lowest vertex stands for the rest.
    fn merge_twins(&mut self, keys: &mut [(u64, u32)]) -> Result<(), session::InvariantError> {
        keys.sort_unstable();
        let mut begin = 0;
        while begin < keys.len() {
            let (key, _) = kernel::at(keys, begin, SITE)?;
            let same = keys
                .iter()
                .skip(begin)
                .take_while(|entry| entry.0 == key)
                .count();
            let group = kernel::span(keys, begin, begin + same, SITE)?;
            for (offset, &(_, head)) in group.iter().enumerate() {
                if kernel::at(&self.size, head as usize, SITE)? == 0 || offset + 1 == same {
                    continue;
                }
                self.mark_lists(head)?;
                for &(_, twin) in group.iter().skip(offset + 1) {
                    if kernel::at(&self.size, twin as usize, SITE)? > 0
                        && self.matches(head, twin)?
                    {
                        self.absorb(head, twin)?;
                    }
                }
            }
            begin += same;
        }
        Ok(())
    }

    fn mark_lists(&mut self, head: u32) -> Result<(), session::InvariantError> {
        self.marks.stamp += 1;
        let missing = session::InvariantError { at: SITE };
        for &vertex in self.vertices.get(head as usize).ok_or(missing)? {
            *kernel::at_mut(&mut self.marks.vertex, vertex as usize, SITE)? = self.marks.stamp;
        }
        for &element in self.elements.get(head as usize).ok_or(missing)? {
            *kernel::at_mut(&mut self.marks.element, element as usize, SITE)? = self.marks.stamp;
        }
        Ok(())
    }

    fn matches(&mut self, head: u32, twin: u32) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError { at: SITE };
        let head_vertices = self.vertices.get(head as usize).ok_or(missing)?;
        let head_elements = self.elements.get(head as usize).ok_or(missing)?;
        let vertices = self.vertices.get(twin as usize).ok_or(missing)?;
        let elements = self.elements.get(twin as usize).ok_or(missing)?;
        if head_vertices.len() != vertices.len() || head_elements.len() != elements.len() {
            return Ok(false);
        }
        self.work += kernel::ops(vertices.len() + elements.len());

        let stamp = self.marks.stamp;
        let marked = |marks: &[u64], slot: &u32| marks.get(*slot as usize) == Some(&stamp);
        Ok(vertices.iter().all(|slot| marked(&self.marks.vertex, slot))
            && elements
                .iter()
                .all(|slot| marked(&self.marks.element, slot)))
    }

    // Folds `twin` into `head`, which may be the pivot being eliminated.
    fn absorb(&mut self, head: u32, twin: u32) -> Result<(), session::InvariantError> {
        let size = std::mem::take(kernel::at_mut(&mut self.size, twin as usize, SITE)?);
        let own = kernel::at_mut(&mut self.size, head as usize, SITE)?;
        if *own > 0 {
            *own += size;
        }
        *kernel::at_mut(&mut self.vertices, twin as usize, SITE)? = Vec::new();
        *kernel::at_mut(&mut self.elements, twin as usize, SITE)? = Vec::new();
        kernel::at_mut(&mut self.merged, head as usize, SITE)?.push(twin);
        Ok(())
    }

    fn total_size(&self, members: &[u32]) -> Result<u32, session::InvariantError> {
        members.iter().try_fold(0_u32, |total, &vertex| {
            Ok(total + kernel::at(&self.size, vertex as usize, SITE)?)
        })
    }

    // Lists every pivot followed by all it stands for, each merge tree walked depth first.
    fn expand(&self, pivots: &[u32]) -> Result<Vec<u32>, session::InvariantError> {
        let mut order = Vec::with_capacity(self.size.len());
        let mut stack = Vec::new();
        for &pivot in pivots {
            stack.push(pivot);
            while let Some(vertex) = stack.pop() {
                order.push(vertex);
                let merged = self
                    .merged
                    .get(vertex as usize)
                    .ok_or(session::InvariantError { at: SITE })?;
                stack.extend(merged.iter().rev().copied());
            }
        }
        if order.len() == self.size.len() {
            Ok(order)
        } else {
            Err(session::InvariantError { at: SITE })
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::barrier::{graph, order, symbolic};
    use crate::{slot, sparse};

    fn clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    fn graph(rows: u32, edges: &[(u32, u32)]) -> graph::Graph {
        let by_column: sparse::Lines<slot::Row, f64> = sparse::Lines::from_lines(
            edges
                .iter()
                .filter(|(a, b)| a != b)
                .map(|&(a, b)| [a.min(b), a.max(b)].map(|row| (slot::Row::from_slot(row), 1.0))),
        );
        let kept = vec![true; by_column.count() as usize];

        graph::Graph::normal(
            &by_column.transposed::<slot::Var>(rows),
            &by_column,
            &kept,
            &mut clock(),
        )
        .unwrap()
        .unwrap()
    }

    fn grid(side: u32) -> graph::Graph {
        let edges: Vec<(u32, u32)> = (0..side * side)
            .flat_map(|at| {
                let right = (at % side + 1 < side).then_some((at, at + 1));
                let below = (at + side < side * side).then_some((at, at + side));
                right.into_iter().chain(below)
            })
            .collect();

        graph(side * side, &edges)
    }

    fn factor_entries(graph: &graph::Graph, order: &[u32]) -> usize {
        symbolic::Symbolic::analyse(graph, order, &mut clock())
            .unwrap()
            .unwrap()
            .entries()
    }

    #[test]
    fn a_star_eliminates_its_leaves_before_its_hub() {
        let star = graph(6, &[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]);
        let order = order::minimum_degree(&star, &mut clock()).unwrap().unwrap();

        assert_eq!(factor_entries(&star, &order), 5);
        assert_eq!(order.first(), Some(&1));
    }

    #[test]
    fn a_grid_fills_far_less_than_in_natural_order_at_every_scale() {
        for side in [8_u32, 16, 32] {
            let grid = grid(side);
            let order = order::minimum_degree(&grid, &mut clock()).unwrap().unwrap();
            let natural: Vec<u32> = (0..side * side).collect();
            let (ordered, natural) = (
                factor_entries(&grid, &order),
                factor_entries(&grid, &natural),
            );

            assert!(4 * ordered < 3 * natural, "{side}: {ordered} vs {natural}");
        }
    }

    #[test]
    fn an_expired_frame_stops_the_ordering() {
        let grid = grid(8);
        let mut clock = clock();
        let mut frame = clock.push_frame_sub_ticks(1);

        assert_eq!(order::minimum_degree(&grid, frame.clock_mut()), Ok(None));
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        #[test]
        fn any_graph_orders_to_the_same_permutation_each_time(
            edges in prop::collection::vec((0_u32..40, 0_u32..40), 0..160),
        ) {
            let graph = graph(40, &edges);
            let first = order::minimum_degree(&graph, &mut clock()).unwrap().unwrap();
            let second = order::minimum_degree(&graph, &mut clock()).unwrap().unwrap();
            let mut sorted = first.clone();
            sorted.sort_unstable();

            prop_assert_eq!(first, second);
            prop_assert_eq!(sorted, (0..40).collect::<Vec<u32>>());
        }
    }
}
