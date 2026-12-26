//! Odd-cycle separation and exact proof-carrying clique/cycle cut construction.

use std::collections::{BTreeMap, BTreeSet, VecDeque, btree_map};

use milp_core::domain;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use super::graph;
use crate::{env as separate, exact};

const MIN_VIOL: f64 = 1e-6;

/// Violated cuts of one separator call, at most one per literal set and right-hand side.
pub(super) struct CutSink<'a> {
    pub(super) env: &'a separate::SeparationEnv<'a>,
    pub(super) min_violation: f64,
    pub(super) cuts: Vec<cut::Cut>,
    min_efficacy: f64,
    seen: BTreeMap<i128, BTreeSet<Vec<structure::BinaryLiteral>>>,
}

impl<'a> CutSink<'a> {
    pub(super) fn new(env: &'a separate::SeparationEnv<'a>) -> Self {
        let settings = &env.control.settings.structural;
        Self {
            env,
            min_violation: settings.min_violation.approximate().max(MIN_VIOL),
            cuts: Vec::new(),
            min_efficacy: settings.min_efficacy.approximate(),
            seen: BTreeMap::new(),
        }
    }

    fn is_seen(&self, rhs: i128, members: &[structure::BinaryLiteral]) -> bool {
        self.seen
            .get(&rhs)
            .is_some_and(|sets| sets.contains(members))
    }

    /// Emits a clique stored in the graph, returning whether it became a cut.
    pub(super) fn emit_stored(
        &mut self,
        entry: &graph::IndexedClique,
        scope: validity::Validity,
    ) -> bool {
        if self.is_seen(1, &entry.members) {
            return false;
        }
        let proof = PackingProof {
            rows: &entry.rows,
            col_premises: &entry.col_premises,
            divisor: entry.divisor,
            validity: scope,
        };
        let Some(found) = packing_cut(self.env, &entry.members, 1, &proof, self.min_efficacy)
        else {
            return false;
        };
        self.seen
            .entry(1)
            .or_default()
            .insert(entry.members.clone());
        self.cuts.push(found);
        true
    }

    /// Emits a greedily grown clique of sorted `members`.
    pub(super) fn emit_lifted(
        &mut self,
        graph: &graph::ConflictAdj,
        members: Vec<structure::BinaryLiteral>,
        scope: validity::Validity,
    ) {
        if self.is_seen(1, &members) {
            return;
        }
        let rows = shared_clique_rows(graph, &members);
        let found = if let &[a, b, c] = members.as_slice()
            && rows.is_empty()
        {
            edge_premises(self.env, graph, [(a, b), (a, c), (b, c)])
                .and_then(|premises| self.half_edge_sum(&members, 1, &premises))
        } else {
            let proof = PackingProof {
                rows: &rows,
                col_premises: &[],
                divisor: 1,
                validity: scope,
            };
            packing_cut(self.env, &members, 1, &proof, self.min_efficacy)
        };
        self.cuts.extend(found);
        self.seen.entry(1).or_default().insert(members);
    }

    /// Emits the odd-cycle cut of `cycle` when it is violated.
    fn emit_cycle(&mut self, graph: &graph::ConflictAdj, cycle: Vec<structure::BinaryLiteral>) {
        let mut members = cycle.clone();
        members.sort();
        if members.windows(2).any(|pair| pair.first() == pair.last()) {
            return;
        }
        let rhs = i128::try_from((cycle.len().saturating_sub(1)) / 2).unwrap_or(0);
        let violated = self.env.literal_sum(&cycle) > (rhs as f64) + self.min_violation;
        if !violated || self.is_seen(rhs, &members) {
            return;
        }
        let edges = cycle
            .iter()
            .copied()
            .zip(cycle.iter().copied().cycle().skip(1));
        let Some(premises) = edge_premises(self.env, graph, edges) else {
            return;
        };
        let found = self.half_edge_sum(&members, rhs, &premises);
        self.cuts.extend(found);
        self.seen.entry(rhs).or_default().insert(members);
    }

    /// Cut `sum members <= rhs` from half the sum of conflicts that cover every member twice.
    fn half_edge_sum(
        &self,
        members: &[structure::BinaryLiteral],
        rhs: i128,
        (rows, validity): &(Vec<(cp::RowPremise, i128)>, validity::Validity),
    ) -> Option<cut::Cut> {
        let proof = PackingProof {
            rows,
            col_premises: &[],
            divisor: 2,
            validity: *validity,
        };
        packing_cut(self.env, members, rhs, &proof, self.min_efficacy)
    }
}

/// Sums the row premises of the given conflicts and joins their validity with the active scope.
fn edge_premises(
    env: &separate::SeparationEnv<'_>,
    graph: &graph::ConflictAdj,
    edges: impl IntoIterator<Item = (structure::BinaryLiteral, structure::BinaryLiteral)>,
) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
    let mut premises: Vec<(cp::RowPremise, i128)> = Vec::new();
    let mut scope = env.scope.validity;
    for (u, v) in edges {
        let edge = graph.edge_between(u, v)?;
        let rows = graph.edge_rows(edge);
        if env.is_certified_vipr() && rows.is_empty() {
            return None;
        }
        scope = separate::join_validity(scope, edge.validity, env.scope.lineage)?;
        for &(premise, mult) in rows {
            match premises.iter_mut().find(|(known, _)| *known == premise) {
                Some((_, weight)) => *weight = weight.checked_add(mult)?,
                None => premises.push((premise, mult)),
            }
        }
    }

    Some((premises, scope))
}

/// Emits violated odd-cycle cuts via shortest-path BFS on the bipartite double cover.
pub(super) fn separate_odd_cycles(
    graph: &graph::ConflictAdj,
    candidates: &[super::Candidate<'_>],
    sink: &mut CutSink<'_>,
    work: &mut u64,
) {
    let mut search = CycleSearch::default();
    for cand in candidates {
        if cand.value <= 0.1 || cand.value >= 0.9 {
            continue;
        }
        if sink.env.must_stop(*work) {
            break;
        }
        if let Some(cycle) = search.shortest_from(sink.env, graph, cand.lit, work) {
            sink.emit_cycle(graph, cycle);
        }
    }
}

/// Literal with the parity of its distance from the start of the search.
type Node = (structure::BinaryLiteral, u8);

/// Buffers of the breadth-first search for odd cycles.
#[derive(Default)]
struct CycleSearch {
    parent: BTreeMap<Node, Node>,
    depth: BTreeMap<Node, usize>,
    queue: VecDeque<Node>,
    visited: BTreeSet<structure::BinaryLiteral>,
}

impl CycleSearch {
    /// Shortest odd closed walk through `start` over tight or near-tight conflicts.
    fn shortest_from(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        graph: &graph::ConflictAdj,
        start: structure::BinaryLiteral,
        work: &mut u64,
    ) -> Option<Vec<structure::BinaryLiteral>> {
        self.parent.clear();
        self.depth.clear();
        self.queue.clear();
        self.depth.insert((start, 0), 0);
        self.queue.push_back((start, 0));

        while let Some(node) = self.queue.pop_front() {
            let (lit, parity) = node;
            if env.must_stop(*work) {
                return None;
            }
            let depth = self.depth.get(&node).copied().unwrap_or(0);
            let next_parity = 1_u8.saturating_sub(parity);
            let Some(clique_ids) = graph.lit_to_cliques.get(&lit) else {
                continue;
            };
            let value = separate::literal_value(lit, env.relaxation.point);
            self.visited.clear();
            let neighbours = clique_ids
                .iter()
                .filter_map(|&idx| graph.cliques.get(idx as usize))
                .flat_map(|clique| clique.members.iter().copied());
            for next in neighbours {
                if env.must_stop(*work) {
                    return None;
                }
                if next.column == lit.column || !self.visited.insert(next) {
                    continue;
                }
                *work = work.saturating_add(1);
                // Only traverse tight or near-tight conflict edges (`x_u + x_v >= 0.75`).
                if value + separate::literal_value(next, env.relaxation.point) < 0.75 {
                    continue;
                }
                if next == start {
                    if next_parity == 1
                        && depth >= 2
                        && let Some(cycle) = self.close_cycle(node, start)
                    {
                        return Some(cycle);
                    }
                    continue;
                }
                if let btree_map::Entry::Vacant(entry) = self.depth.entry((next, next_parity)) {
                    entry.insert(depth + 1);
                    self.parent.insert((next, next_parity), node);
                    self.queue.push_back((next, next_parity));
                }
            }
        }

        None
    }

    /// Reads the walk from `last` back to `start` when it has odd length.
    fn close_cycle(
        &self,
        last: Node,
        start: structure::BinaryLiteral,
    ) -> Option<Vec<structure::BinaryLiteral>> {
        let mut cycle = vec![last.0];
        let mut cursor = last;
        while let Some(&prev) = self.parent.get(&cursor) {
            if prev.0 != start {
                cycle.push(prev.0);
            }
            cursor = prev;
        }
        cycle.push(start);

        (cycle.len() >= 3 && !cycle.len().is_multiple_of(2)).then_some(cycle)
    }
}

/// Row premises shared by every conflict of `clique`, empty when its conflicts differ.
fn shared_clique_rows(
    graph: &graph::ConflictAdj,
    clique: &[structure::BinaryLiteral],
) -> Vec<(cp::RowPremise, i128)> {
    let (Some(&first), Some(&second)) = (clique.first(), clique.get(1)) else {
        return Vec::new();
    };
    let Some(seed_edge) = graph.edge_between(first, second) else {
        return Vec::new();
    };
    let seed_rows = graph.edge_rows(seed_edge);
    if seed_rows.is_empty() {
        return Vec::new();
    }
    let all_same = clique.iter().enumerate().all(|(i, &u)| {
        clique.iter().skip(i + 1).all(|&v| {
            graph
                .edge_between(u, v)
                .is_some_and(|e| graph.edge_rows(e) == seed_rows)
        })
    });
    if all_same {
        seed_rows.to_vec()
    } else {
        Vec::new()
    }
}

/// Combination proving a set packing inequality after integer rounding.
struct PackingProof<'a> {
    rows: &'a [(cp::RowPremise, i128)],
    /// Column premises of the source row, which already cover complemented members.
    col_premises: &'a [(cp::ColumnPremise, i128)],
    divisor: i128,
    validity: validity::Validity,
}

/// Builds the cut `sum members <= rhs` when it separates the relaxation point.
fn packing_cut(
    env: &separate::SeparationEnv<'_>,
    members: &[structure::BinaryLiteral],
    rhs: i128,
    proof: &PackingProof<'_>,
    min_efficacy: f64,
) -> Option<cut::Cut> {
    if members.len() < 2
        || proof.divisor <= 0
        || (env.is_certified_vipr() && proof.rows.is_empty())
        || !members.iter().all(|lit| env.is_binary(lit.column))
    {
        return None;
    }
    let mut terms = Vec::with_capacity(members.len());
    let mut col_premises = proof.col_premises.to_vec();
    let mut upper = rhs;
    for &lit in members {
        let (term, constant) = separate::literal_restore(lit, 1)?;
        terms.push(term);
        upper = upper.checked_sub(constant)?;
        if lit.polarity == structure::BinaryPolarity::Zero && proof.col_premises.is_empty() {
            col_premises.push((
                cp::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                proof.divisor,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            lit.column,
            true,
            proof.divisor,
            &mut col_premises,
        );
    }

    let deriv = exact::Derivation::raw_exact(terms, upper)?;
    let proof = cp::CutProof::combined(
        env.scope.guard(proof.validity),
        cp::CombinedProof::new(
            proof.rows.to_vec(),
            col_premises,
            proof.divisor,
            cp::RoundMode::IntegerRounded,
        ),
    );

    separate::finalize_separated(&deriv, cut::SeparatorSlot::Clique, env, proof, min_efficacy)
}
