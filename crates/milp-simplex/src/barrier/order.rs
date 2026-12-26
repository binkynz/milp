//! Deterministic approximate minimum fill ordering on a quotient graph.
//!
//! A vertex stands for all the indistinguishable ones merged into it. The next pivot is the one
//! expected to fill least, `(d(d - 1) - c(c - 1)) / 2` entries for an approximate external degree
//! `d` of which `c` form a clique already, over the square root of the vertices it stands for:
//! wide blocks are eliminated in fewer passes. Equal scores resolve to the lowest vertex.
//! Vertices left with no external neighbour are eliminated with the pivot, and an element whose
//! vertices all lie in the new one is absorbed into it.
//!
//! The neighbours an element covers leave a vertex's own list, but reading a long list anew for
//! every pivot next to it would take quadratic time. It is only read again once a good part of it
//! may be covered, and until then the vertex counts as adjacent to all that was left.
//!
//! The ordering can stop between pivots and go on later. What it has eliminated, and the clique
//! the last pivot left behind, bound the work of the factor from below all along, so a caller can
//! give up on heavy fill long before it is all there.
//!
//! # References
//!
//! - Patrick R. Amestoy, Timothy A. Davis, Iain S. Duff (1996). An approximate minimum degree ordering algorithm. SIAM Journal on Matrix Analysis and Applications 17(4):886-905.
//! - Edward Rothberg, Stanley C. Eisenstat (1998). Node selection strategies for bottom-up sparse matrix ordering. SIAM Journal on Matrix Analysis and Applications 19(3):682-695.

use std::cmp;
use std::collections::BinaryHeap;

use milp_core::clock;
use milp_core::index::Key as _;

use super::coord::EqIdx;
use super::{graph, kernel};
use crate::session;

const SITE: &&str = &"barrier::order";
// Queue entries per vertex kept before outdated ones are cleared out.
const SLACK: usize = 4;
// Share of a list that may be covered, as a divisor, before it is read again.
const COVERED: u32 = 8;

/// An elimination order in the making.
#[derive(Clone, Debug)]
pub(super) struct Ordering {
    quotient: Quotient,
    pivots: Vec<EqIdx>,
    remaining: u32,
    // Multiply-adds of the columns eliminated so far, and the most any point of the ordering has
    // shown the whole factor to need.
    eliminated: u64,
    least: u64,
}

/// How [`Ordering::advance`] went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Progress {
    Done,
    /// The clock frame expired.
    Expired,
    /// The factor is known to need more than the caller will pay.
    Heavy,
}

impl Ordering {
    pub(super) fn new(
        graph: &graph::Graph,
        clock: &mut clock::DetClock,
    ) -> Result<Ordering, session::InvariantError> {
        let remaining = graph.vertices();
        kernel::Step::Walk.charge(clock, kernel::ops(2 * graph.edges()));
        kernel::Step::Setup.charge(clock, u64::from(remaining));

        Ok(Ordering {
            quotient: Quotient::new(graph)?,
            pivots: Vec::new(),
            remaining,
            eliminated: 0,
            least: 0,
        })
    }

    /// Eliminates vertices until none is left, the clock frame expires, or `heavy` holds for a
    /// number of multiply-adds the factor needs at least.
    pub(super) fn advance(
        &mut self,
        heavy: impl Fn(u64) -> bool,
        clock: &mut clock::DetClock,
    ) -> Result<Progress, session::InvariantError> {
        loop {
            if heavy(self.least) {
                return Ok(Progress::Heavy);
            }
            let Some(pivot) = self.quotient.next_pivot()? else {
                return Ok(Progress::Done);
            };
            self.pivots.push(pivot);
            self.quotient.work = Work::default();
            let (gone, below) = self.quotient.eliminate(pivot, self.remaining)?;
            self.remaining -= gone;
            let clique = triangle(u64::from(below));
            self.eliminated = self
                .eliminated
                .saturating_add(triangle(u64::from(below) + u64::from(gone)) - clique);
            self.least = self.least.max(self.eliminated.saturating_add(clique));
            self.quotient.work.charge(clock);
            if clock.is_frame_expired() {
                return Ok(Progress::Expired);
            }
        }
    }

    /// Position to vertex, once every vertex is eliminated.
    pub(super) fn order(&self) -> Result<Vec<EqIdx>, session::InvariantError> {
        self.quotient.expand(&self.pivots)
    }
}

// Multiply-adds of eliminating a clique of `count` vertices; saturates at counts whose cube does.
fn triangle(count: u64) -> u64 {
    let pairs = count.saturating_mul(count.saturating_sub(1));

    pairs.saturating_mul(2 * count + 8) / 12 + count
}

// Orders pivots of external degree `degree`, `clique` of it already joined, that stand for `size`
// vertices. Bits of nonnegative floats sort like the floats.
fn score(degree: u32, clique: u32, size: u32) -> u64 {
    let pairs = |count: u32| u64::from(count) * u64::from(count.saturating_sub(1)) / 2;
    let fill = pairs(degree).saturating_sub(pairs(clique)) as f64;

    (fill / f64::from(size.max(1)).sqrt()).to_bits()
}

/// Quotient graph: each live vertex sees plain neighbours and elements (eliminated pivots).
#[derive(Clone, Debug)]
struct Quotient {
    vertices: Vec<Vec<EqIdx>>,
    elements: Vec<Vec<EqIdx>>,
    // The live vertices of each element, and their total size; an absorbed element weighs 0.
    members: Vec<Vec<EqIdx>>,
    weight: Vec<u32>,
    // How many original vertices each supervariable stands for; 0 once merged or eliminated.
    size: Vec<u32>,
    degree: Vec<u32>,
    merged: Vec<Vec<EqIdx>>,
    listed: Vec<Listed>,
    queue: Queue,
    marks: Marks,
    work: Work,
}

/// What the list of plain neighbours of a vertex came to when it was last read.
#[derive(Clone, Debug, Default)]
struct Listed {
    size: u32,
    key: u64,
    // The elements the vertex has joined since, and the most of `size` they can have covered.
    joined: Vec<EqIdx>,
    covered: u32,
}

/// Live vertices by score. An entry is outdated once its vertex has another score or is gone.
#[derive(Clone, Debug)]
struct Queue {
    entries: BinaryHeap<cmp::Reverse<(u64, EqIdx)>>,
    score: Vec<u64>,
}

/// Stamped scratch: a slot counts as marked only while it holds the current stamp.
#[derive(Clone, Debug)]
struct Marks {
    vertex: Vec<u64>,
    element: Vec<u64>,
    // The last vertex whose list was read with the slot in an element it joined.
    covered: Vec<EqIdx>,
    // Size of an element outside the pivot's vertices, valid while its mark is current.
    outside: Vec<u32>,
    stamp: u64,
}

/// What one elimination did: list entries read, and vertices taken up.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    read: u64,
    taken: u64,
}

impl Work {
    // Taking up a vertex rebuilds its lists and queues it anew; a pivot costs as much as a few.
    fn charge(self, clock: &mut clock::DetClock) {
        const VERTEX: u64 = 28;
        const PIVOT: u64 = 4;

        kernel::Step::Walk.charge(clock, self.read);
        kernel::Step::Setup.charge(clock, VERTEX * (self.taken + PIVOT));
    }
}

impl Quotient {
    fn new(graph: &graph::Graph) -> Result<Quotient, session::InvariantError> {
        let count = graph.vertices() as usize;
        let mut vertices = Vec::with_capacity(count);
        let mut degree = Vec::with_capacity(count);
        let mut score = Vec::with_capacity(count);
        let mut listed = Vec::with_capacity(count);
        for vertex in EqIdx::all().take(count) {
            let line = graph.neighbours(vertex)?.to_vec();
            let length = kernel::narrow(line.len(), SITE)?;
            degree.push(length);
            score.push(self::score(length, 0, 1));
            listed.push(Listed {
                size: length,
                key: line.iter().map(|&other| u64::from(other.get())).sum(),
                ..Listed::default()
            });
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
            listed,
            queue: Queue {
                entries: score
                    .iter()
                    .copied()
                    .zip(EqIdx::all())
                    .map(cmp::Reverse)
                    .collect(),
                score,
            },
            marks: Marks {
                vertex: vec![0; count],
                element: vec![0; count],
                covered: vec![EqIdx::NONE; count],
                outside: vec![0; count],
                stamp: 0,
            },
            work: Work::default(),
        })
    }

    // Takes the live vertex of the lowest score off the queue.
    fn next_pivot(&mut self) -> Result<Option<EqIdx>, session::InvariantError> {
        while let Some(cmp::Reverse((score, vertex))) = self.queue.entries.pop() {
            let slot = vertex.slot();
            if kernel::at(&self.size, slot, SITE)? > 0
                && kernel::at(&self.queue.score, slot, SITE)? == score
            {
                return Ok(Some(vertex));
            }
        }
        Ok(None)
    }

    // Eliminates `pivot`, already off the queue. Returns how many original vertices went and how
    // many the clique they leave behind has.
    fn eliminate(
        &mut self,
        pivot: EqIdx,
        remaining: u32,
    ) -> Result<(u32, u32), session::InvariantError> {
        let mut members = self.form_element(pivot)?;
        self.measure_overlaps(&members)?;

        let mut gone = kernel::at(&self.size, pivot.slot(), SITE)?;
        *kernel::at_mut(&mut self.size, pivot.slot(), SITE)? = 0;

        let covered = gone.saturating_add(self.total_size(&members)?);
        let mut keys = Vec::with_capacity(members.len());
        for &vertex in &members {
            match self.refresh(pivot, vertex, covered)? {
                Some(key) => keys.push((key, vertex)),
                None => {
                    gone += kernel::at(&self.size, vertex.slot(), SITE)?;
                    self.absorb(pivot, vertex)?;
                }
            }
        }
        self.merge_twins(&mut keys)?;

        members.retain(|&vertex| self.size.get(vertex.slot()).is_some_and(|&size| size > 0));
        let weight = self.total_size(&members)?;
        for &vertex in &members {
            let slot = vertex.slot();
            let own = kernel::at(&self.size, slot, SITE)?;
            let degree = kernel::at(&self.degree, slot, SITE)?
                .saturating_add(weight.saturating_sub(own))
                .min(remaining.saturating_sub(gone).saturating_sub(own));
            *kernel::at_mut(&mut self.degree, slot, SITE)? = degree;
            let score = score(degree, weight.saturating_sub(own), own);
            *kernel::at_mut(&mut self.queue.score, slot, SITE)? = score;
            self.queue.entries.push(cmp::Reverse((score, vertex)));
        }
        *kernel::at_mut(&mut self.weight, pivot.slot(), SITE)? = weight;
        *kernel::at_mut(&mut self.members, pivot.slot(), SITE)? = members;
        self.clear_queue();
        Ok((gone, weight))
    }

    fn clear_queue(&mut self) {
        let Quotient { queue, size, .. } = self;
        if queue.entries.len() > SLACK * size.len() {
            queue.entries.retain(|&cmp::Reverse((score, vertex))| {
                let slot = vertex.slot();
                size.get(slot).is_some_and(|&size| size > 0)
                    && queue.score.get(slot) == Some(&score)
            });
        }
    }

    // Gathers the live neighbours of `pivot` through vertices and elements, absorbing the
    // elements, and marks them with a fresh stamp.
    fn form_element(&mut self, pivot: EqIdx) -> Result<Vec<EqIdx>, session::InvariantError> {
        self.marks.stamp += 1;
        *kernel::at_mut(&mut self.marks.vertex, pivot.slot(), SITE)? = self.marks.stamp;
        let mut members = Vec::new();
        let direct = std::mem::take(kernel::at_mut(&mut self.vertices, pivot.slot(), SITE)?);
        self.gather(&direct, &mut members)?;
        let elements = std::mem::take(kernel::at_mut(&mut self.elements, pivot.slot(), SITE)?);
        for element in elements {
            let weight = kernel::at_mut(&mut self.weight, element.slot(), SITE)?;
            if *weight == 0 {
                continue;
            }
            *weight = 0;
            let inner = std::mem::take(kernel::at_mut(&mut self.members, element.slot(), SITE)?);
            self.gather(&inner, &mut members)?;
        }
        Ok(members)
    }

    fn gather(
        &mut self,
        from: &[EqIdx],
        members: &mut Vec<EqIdx>,
    ) -> Result<(), session::InvariantError> {
        self.work.read += kernel::ops(from.len());
        for &vertex in from {
            let mark = kernel::at_mut(&mut self.marks.vertex, vertex.slot(), SITE)?;
            if *mark == self.marks.stamp || kernel::at(&self.size, vertex.slot(), SITE)? == 0 {
                continue;
            }
            *mark = self.marks.stamp;
            members.push(vertex);
        }
        Ok(())
    }

    // For every element touching the new one, the size of its part outside the new one.
    fn measure_overlaps(&mut self, members: &[EqIdx]) -> Result<(), session::InvariantError> {
        self.work.taken += kernel::ops(members.len());
        for &vertex in members {
            let slot = vertex.slot();
            let size = kernel::at(&self.size, slot, SITE)?;
            for &element in self
                .elements
                .get(slot)
                .ok_or(session::InvariantError { at: SITE })?
            {
                self.work.read += 1;
                let mark = kernel::at_mut(&mut self.marks.element, element.slot(), SITE)?;
                let outside = kernel::at_mut(&mut self.marks.outside, element.slot(), SITE)?;
                if *mark != self.marks.stamp {
                    *mark = self.marks.stamp;
                    *outside = kernel::at(&self.weight, element.slot(), SITE)?;
                }
                *outside = outside.saturating_sub(size);
            }
        }
        Ok(())
    }

    // Prunes the lists of `vertex` against the new element, which covers `covered` vertices with
    // its pivot, and stores its degree outside that element. Returns its twin-detection key, or
    // `None` when nothing outside is left.
    fn refresh(
        &mut self,
        pivot: EqIdx,
        vertex: EqIdx,
        covered: u32,
    ) -> Result<Option<u64>, session::InvariantError> {
        let slot = vertex.slot();
        let mut external = 0_u32;
        let mut key = u64::from(pivot.get());

        let mut elements = std::mem::take(kernel::at_mut(&mut self.elements, slot, SITE)?);
        self.work.read += kernel::ops(elements.len());
        let mut live = 0;
        for index in 0..elements.len() {
            let element = kernel::at(&elements, index, SITE)?;
            let outside = kernel::at(&self.marks.outside, element.slot(), SITE)?;
            let weight = kernel::at_mut(&mut self.weight, element.slot(), SITE)?;
            if *weight == 0 {
                continue;
            }
            if outside == 0 {
                *weight = 0;
                *kernel::at_mut(&mut self.members, element.slot(), SITE)? = Vec::new();
                continue;
            }
            external = external.saturating_add(outside);
            key = key.wrapping_add(u64::from(element.get()));
            *kernel::at_mut(&mut elements, live, SITE)? = element;
            live += 1;
        }
        elements.truncate(live);
        elements.push(pivot);
        *kernel::at_mut(&mut self.elements, slot, SITE)? = elements;

        let listed = kernel::at_mut(&mut self.listed, slot, SITE)?;
        listed.covered = listed.covered.saturating_add(covered);
        if listed.covered > listed.size / COVERED {
            self.prune(vertex)?;
        } else {
            listed.joined.push(pivot);
        }
        let listed = self
            .listed
            .get(slot)
            .ok_or(session::InvariantError { at: SITE })?;
        external = external.saturating_add(listed.size);
        key = key.wrapping_add(listed.key);

        if external == 0 {
            return Ok(None);
        }
        // Elements may overlap outside the new one, so the previous degree can be the tighter bound.
        let degree = kernel::at_mut(&mut self.degree, slot, SITE)?;
        *degree = external.min(*degree);
        Ok(Some(key))
    }

    // Takes the vertices that are gone, marked as covered, or in an element that `vertex` has joined
    // since off its list of plain neighbours.
    fn prune(&mut self, vertex: EqIdx) -> Result<(), session::InvariantError> {
        let slot = vertex.slot();
        let joined = std::mem::take(kernel::at_mut(&mut self.listed, slot, SITE)?).joined;
        for element in joined {
            let members = self
                .members
                .get(element.slot())
                .ok_or(session::InvariantError { at: SITE })?;
            self.work.read += kernel::ops(members.len());
            for &member in members {
                *kernel::at_mut(&mut self.marks.covered, member.slot(), SITE)? = vertex;
            }
        }
        let mut listed = Listed::default();
        let mut vertices = std::mem::take(kernel::at_mut(&mut self.vertices, slot, SITE)?);
        self.work.read += kernel::ops(vertices.len());
        let mut live = 0;
        for index in 0..vertices.len() {
            let other = kernel::at(&vertices, index, SITE)?;
            let size = kernel::at(&self.size, other.slot(), SITE)?;
            if size == 0
                || kernel::at(&self.marks.vertex, other.slot(), SITE)? == self.marks.stamp
                || kernel::at(&self.marks.covered, other.slot(), SITE)? == vertex
            {
                continue;
            }
            listed.size = listed.size.saturating_add(size);
            listed.key = listed.key.wrapping_add(u64::from(other.get()));
            *kernel::at_mut(&mut vertices, live, SITE)? = other;
            live += 1;
        }
        vertices.truncate(live);
        *kernel::at_mut(&mut self.vertices, slot, SITE)? = vertices;
        *kernel::at_mut(&mut self.listed, slot, SITE)? = listed;
        Ok(())
    }

    // Merges vertices with equal keys whose lists agree; the lowest vertex stands for the rest.
    fn merge_twins(&mut self, keys: &mut [(u64, EqIdx)]) -> Result<(), session::InvariantError> {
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
                if kernel::at(&self.size, head.slot(), SITE)? == 0 || offset + 1 == same {
                    continue;
                }
                self.mark_lists(head)?;
                for &(_, twin) in group.iter().skip(offset + 1) {
                    if kernel::at(&self.size, twin.slot(), SITE)? > 0 && self.matches(head, twin)? {
                        self.absorb(head, twin)?;
                    }
                }
            }
            begin += same;
        }
        Ok(())
    }

    fn mark_lists(&mut self, head: EqIdx) -> Result<(), session::InvariantError> {
        self.marks.stamp += 1;
        let missing = session::InvariantError { at: SITE };
        for &vertex in self.vertices.get(head.slot()).ok_or(missing)? {
            *kernel::at_mut(&mut self.marks.vertex, vertex.slot(), SITE)? = self.marks.stamp;
        }
        for &element in self.elements.get(head.slot()).ok_or(missing)? {
            *kernel::at_mut(&mut self.marks.element, element.slot(), SITE)? = self.marks.stamp;
        }
        Ok(())
    }

    fn matches(&mut self, head: EqIdx, twin: EqIdx) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError { at: SITE };
        let head_vertices = self.vertices.get(head.slot()).ok_or(missing)?;
        let head_elements = self.elements.get(head.slot()).ok_or(missing)?;
        let vertices = self.vertices.get(twin.slot()).ok_or(missing)?;
        let elements = self.elements.get(twin.slot()).ok_or(missing)?;
        if head_vertices.len() != vertices.len() || head_elements.len() != elements.len() {
            return Ok(false);
        }
        self.work.read += kernel::ops(vertices.len() + elements.len());

        let stamp = self.marks.stamp;
        let marked = |marks: &[u64], slot: &EqIdx| marks.get(slot.slot()) == Some(&stamp);
        Ok(vertices.iter().all(|slot| marked(&self.marks.vertex, slot))
            && elements
                .iter()
                .all(|slot| marked(&self.marks.element, slot)))
    }

    // Folds `twin` into `head`, which may be the pivot being eliminated.
    fn absorb(&mut self, head: EqIdx, twin: EqIdx) -> Result<(), session::InvariantError> {
        let size = std::mem::take(kernel::at_mut(&mut self.size, twin.slot(), SITE)?);
        let own = kernel::at_mut(&mut self.size, head.slot(), SITE)?;
        if *own > 0 {
            *own += size;
        }
        *kernel::at_mut(&mut self.vertices, twin.slot(), SITE)? = Vec::new();
        *kernel::at_mut(&mut self.elements, twin.slot(), SITE)? = Vec::new();
        kernel::at_mut(&mut self.merged, head.slot(), SITE)?.push(twin);
        Ok(())
    }

    fn total_size(&self, members: &[EqIdx]) -> Result<u32, session::InvariantError> {
        members.iter().try_fold(0_u32, |total, &vertex| {
            Ok(total + kernel::at(&self.size, vertex.slot(), SITE)?)
        })
    }

    // Lists every pivot followed by all it stands for, each merge tree walked depth first.
    fn expand(&self, pivots: &[EqIdx]) -> Result<Vec<EqIdx>, session::InvariantError> {
        let mut order = Vec::with_capacity(self.size.len());
        let mut stack = Vec::new();
        for &pivot in pivots {
            stack.push(pivot);
            while let Some(vertex) = stack.pop() {
                order.push(vertex);
                let merged = self
                    .merged
                    .get(vertex.slot())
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

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::{fixture, graph, order};
    use crate::sparse;

    fn clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    fn graph(rows: u32, edges: &[(u32, u32)]) -> graph::Graph {
        let by_column: sparse::Lines<EqIdx, f64> = sparse::Lines::from_lines(
            edges
                .iter()
                .filter(|(a, b)| a != b)
                .map(|&(a, b)| [a.min(b), a.max(b)].map(|row| (EqIdx::from_slot(row), 1.0))),
        );
        let kept = vec![true; by_column.count() as usize];

        graph::Graph::normal(
            &by_column.transposed::<ColIdx>(rows),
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

    fn factor_entries(graph: &graph::Graph, order: &[EqIdx]) -> usize {
        fixture::symbolic(graph, order, &mut clock()).entries()
    }

    #[test]
    fn a_star_eliminates_its_leaves_before_its_hub() {
        let star = graph(6, &[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]);
        let order = fixture::order(&star, &mut clock());

        assert_eq!(factor_entries(&star, &order), 5);
        assert_eq!(order.first(), Some(&EqIdx::from_slot(1)));
    }

    #[test]
    fn a_grid_fills_far_less_than_in_natural_order_at_every_scale() {
        for side in [8_u32, 16, 32] {
            let grid = grid(side);
            let order = fixture::order(&grid, &mut clock());
            let natural = fixture::natural(side * side);
            let (ordered, natural) = (
                factor_entries(&grid, &order),
                factor_entries(&grid, &natural),
            );

            assert!(4 * ordered < 3 * natural, "{side}: {ordered} vs {natural}");
        }
    }

    // Every leaf joins the same hubs, so reading the hubs' lists for each would take quadratic time.
    #[test]
    fn long_lists_are_not_read_again_for_every_pivot() {
        const HUBS: u32 = 8;
        let read = |leaves: u32| {
            let edges: Vec<(u32, u32)> = (0..leaves)
                .flat_map(|leaf| (0..HUBS).map(move |hub| (hub, HUBS + leaf)))
                .collect();
            let graph = graph(HUBS + leaves, &edges);
            let mut clock = clock();
            fixture::order(&graph, &mut clock);
            clock.spent_sub_ticks()
        };

        assert!(read(4_000) < 5 * read(1_000));
    }

    #[test]
    fn scores_rank_by_new_fill_and_favour_wide_blocks() {
        assert_eq!(order::score(5, 5, 1), 0);
        assert!(order::score(6, 5, 1) < order::score(4, 0, 1));
        assert!(order::score(6, 0, 4) < order::score(6, 0, 1));
        assert_eq!(order::score(1, 0, 1), order::score(0, 0, 9));
    }

    #[test]
    fn an_ordering_stops_as_soon_as_its_fill_is_too_heavy() {
        let grid = grid(24);
        let whole = {
            let mut clock = clock();
            fixture::order(&grid, &mut clock);
            clock.spent_sub_ticks()
        };
        let mut clock = clock();
        let mut ordering = order::Ordering::new(&grid, &mut clock).unwrap();

        let progress = ordering.advance(|least| least > 4_000, &mut clock);
        assert_eq!(progress, Ok(order::Progress::Heavy));
        assert!(clock.spent_sub_ticks() < whole);
        assert!(ordering.order().is_err(), "vertices are left");

        let progress = ordering.advance(|_| false, &mut clock);
        assert_eq!(progress, Ok(order::Progress::Done));
        assert_eq!(clock.spent_sub_ticks(), whole);
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        // Frames of any size only cut the ordering into pieces, and the bound it gives on the way
        // never exceeds what the factor takes.
        #[test]
        fn any_graph_orders_to_the_same_permutation_however_often_it_stops(
            edges in prop::collection::vec((0_u32..40, 0_u32..40), 0..160),
            budget in 1_u64..2_000,
        ) {
            let graph = graph(40, &edges);
            let order = fixture::order(&graph, &mut clock());
            let mut sorted = order.clone();
            sorted.sort_unstable();
            prop_assert_eq!(sorted, fixture::natural(40));

            let operations = fixture::symbolic(&graph, &order, &mut clock()).operations();
            let mut clock = clock();
            let mut pieces = order::Ordering::new(&graph, &mut clock).unwrap();
            loop {
                let mut frame = clock.push_frame_sub_ticks(budget);
                let progress = pieces.advance(|least| least > operations, frame.clock_mut());
                match progress.unwrap() {
                    order::Progress::Done => break,
                    order::Progress::Expired => {}
                    order::Progress::Heavy => prop_assert!(false, "more than {operations}"),
                }
            }
            prop_assert_eq!(pieces.order().unwrap(), order);
        }
    }
}
