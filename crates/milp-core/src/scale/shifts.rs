//! Difference constraints over power-of-two exponents.
//!
//! Each node is an unknown exponent and each edge states `to <= from + weight`. Relaxing the edges
//! from an all-zero start converges to the greatest solution without positive exponents, or closes
//! a cycle of negative weight in the graph of last improvements, which proves that no solution
//! exists. All weights are integers, so both outcomes are exact, and a fixed edge order makes them
//! deterministic.

use super::divisor::Magnitude;
use super::line::Entry;
use crate::invariant::{self, Origin};

/// Unknown exponent of a [`System`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Node(usize);

impl Node {
    /// Looks up the entry of this node in a table with one entry per node.
    fn of<T>(self, table: &[T]) -> Result<&T, invariant::Error> {
        table.get(self.0).ok_or_else(unknown_node)
    }

    /// Mutable counterpart of [`of`](Self::of).
    fn of_mut<T>(self, table: &mut [T]) -> Result<&mut T, invariant::Error> {
        table.get_mut(self.0).ok_or_else(unknown_node)
    }
}

fn unknown_node() -> invariant::Error {
    invariant::Error::new(Origin::Core, "unknown scaling exponent")
}

/// Constraint `to <= from + weight`.
#[derive(Clone, Copy, Debug)]
struct Edge {
    from: Node,
    to: Node,
    weight: i64,
    /// Entry whose limit this edge enforces; `None` when it enforces integrality.
    entry: Option<Entry>,
}

/// System of difference constraints under construction.
#[derive(Clone, Debug)]
pub(super) struct System {
    exponents: Vec<i64>,
    edges: Vec<Edge>,
}

impl System {
    /// Exponent that every other one is measured against.
    pub(super) const ORIGIN: Node = Node(0);

    /// Creates a system that contains only [`ORIGIN`](Self::ORIGIN).
    pub(super) fn new() -> System {
        System {
            exponents: vec![0],
            edges: Vec::new(),
        }
    }

    /// Adds an unknown exponent.
    pub(super) fn add_node(&mut self) -> Node {
        self.exponents.push(0);
        Node(self.exponents.len() - 1)
    }

    /// Requires `integer * 2^(value - unit)` to be an integer of magnitude at most `2^bits`.
    pub(super) fn constrain(
        &mut self,
        value: Node,
        unit: Node,
        integer: Magnitude,
        bits: u32,
        entry: Entry,
    ) -> Result<(), invariant::Error> {
        let Magnitude { twos, odd_bits } = integer;
        let limit_weight = i64::from(bits)
            .checked_sub(odd_bits)
            .and_then(|weight| weight.checked_sub(twos))
            .ok_or_else(|| invariant::Error::new(Origin::Core, "scaling edge weight overflow"))?;
        self.edges.push(Edge {
            from: value,
            to: unit,
            weight: twos,
            entry: None,
        });
        self.edges.push(Edge {
            from: unit,
            to: value,
            weight: limit_weight,
            entry: Some(entry),
        });
        Ok(())
    }

    /// Returns `true` if all exponents can stay zero.
    pub(super) fn is_satisfied(&self) -> bool {
        self.edges.iter().all(|edge| edge.weight >= 0)
    }

    /// Finds exponents that satisfy every constraint.
    ///
    /// Returns an entry that takes part in a contradiction when there are none.
    pub(super) fn solve(&mut self) -> Result<Option<Entry>, invariant::Error> {
        let max_iterations = self.exponents.len();
        let mut parents: Vec<Option<Edge>> = vec![None; max_iterations];
        for _ in 0..max_iterations {
            let mut is_changed = false;
            for edge in &self.edges {
                let candidate = edge
                    .from
                    .of(&self.exponents)?
                    .checked_add(edge.weight)
                    .ok_or_else(|| {
                        invariant::Error::new(Origin::Core, "scaling exponent overflow")
                    })?;
                let exponent = edge.to.of_mut(&mut self.exponents)?;
                if candidate < *exponent {
                    *exponent = candidate;
                    *edge.to.of_mut(&mut parents)? = Some(*edge);
                    is_changed = true;
                }
            }
            if !is_changed {
                return Ok(None);
            }
            if let Some(node) = find_cycle(&parents)? {
                return limit_on_cycle(&parents, node).map(Some);
            }
        }
        if let Some(node) = find_cycle(&parents)? {
            return limit_on_cycle(&parents, node).map(Some);
        }
        Err(invariant::Error::new(
            Origin::Core,
            "scaling difference constraints exceeded iteration limit",
        ))
    }

    /// Returns the solved exponent of `node` relative to [`ORIGIN`](Self::ORIGIN).
    pub(super) fn exponent(&self, node: Node) -> Result<i64, invariant::Error> {
        node.of(&self.exponents)?
            .checked_sub(*System::ORIGIN.of(&self.exponents)?)
            .ok_or_else(|| invariant::Error::new(Origin::Core, "scaling exponent overflow"))
    }
}

/// Returns a node on a cycle of last improvements, if there is one.
fn find_cycle(parents: &[Option<Edge>]) -> Result<Option<Node>, invariant::Error> {
    // Each node remembers the walk that reached it first; meeting the own walk closes a cycle.
    let mut walks: Vec<Option<Node>> = vec![None; parents.len()];
    for start in (0..parents.len()).map(Node) {
        let mut node = start;
        loop {
            let walk = node.of_mut(&mut walks)?;
            if let Some(earlier) = *walk {
                if earlier == start {
                    return Ok(Some(node));
                }
                break;
            }
            *walk = Some(start);
            match node.of(parents)? {
                Some(edge) => node = edge.from,
                None => break,
            }
        }
    }
    Ok(None)
}

/// Returns the first limited entry on the cycle through `start`.
///
/// Zero exponents satisfy all integrality edges, so a contradiction involves at least one limit.
fn limit_on_cycle(parents: &[Option<Edge>], start: Node) -> Result<Entry, invariant::Error> {
    let mut node = start;
    while let Some(edge) = node.of(parents)? {
        if let Some(entry) = edge.entry {
            return Ok(entry);
        }
        node = edge.from;
        if node == start {
            break;
        }
    }
    Err(invariant::Error::new(
        Origin::Core,
        "scaling contradiction without a limit",
    ))
}
