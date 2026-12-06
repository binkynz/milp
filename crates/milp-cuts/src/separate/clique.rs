//! Conflict-graph clique and odd-cycle cuts over [`milp_lp::structure::Structure`].
//!
//! # References
//!
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical
//!   Programming 5(1):199-215.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::model::row as model_row;
use milp_core::space::validity;
use milp_lp::structure::{self, graph};

use crate::{cut, exact, separate};

const MAX_CANDIDATE_LITERALS: usize = 300;
const MAX_STARTS: usize = 64;
const MAX_ODD_CYCLE_SEEDS: usize = 32;
const VIOLATION_EPS: f64 = 1e-6;

#[derive(Clone, Debug)]
struct ConflictEdge {
    neighbor: graph::BinaryLiteral,
    validity: validity::Validity,
}

#[derive(Default)]
struct ConflictAdj {
    adj: BTreeMap<graph::BinaryLiteral, Vec<ConflictEdge>>,
    cliques: Vec<(
        Vec<graph::BinaryLiteral>,
        Option<model_row::Id>,
        validity::Validity,
    )>,
}

impl ConflictAdj {
    fn from_structure_and_bases(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
    ) -> Self {
        let mut out = Self::default();

        // 1. Ingest cliques from `Structure::cliques` valid at `(env.scope.level, env.scope.lineage)`.
        for rec in env.model.structure.cliques.records() {
            if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
                continue;
            }
            if rec.members.len() < 2 {
                continue;
            }
            let valid_members: Vec<graph::BinaryLiteral> = rec
                .members
                .iter()
                .copied()
                .filter(|lit| {
                    separate::is_binary_column(
                        env.model.problem,
                        env.relaxation.col_sides,
                        lit.column,
                    )
                })
                .collect();
            if valid_members.len() >= 2 {
                out.add_clique(valid_members, rec.support_row, rec.validity);
            }
        }

        // 2. Ingest binary-to-binary implications from `Structure::implications`.
        for rec in env.model.structure.implications.records() {
            if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
                continue;
            }
            if !separate::is_binary_column(
                env.model.problem,
                env.relaxation.col_sides,
                rec.antecedent,
            ) {
                continue;
            }
            for (pol_ant, imp_opt) in [
                (graph::LiteralPolarity::Positive, rec.when_one),
                (graph::LiteralPolarity::Negative, rec.when_zero),
            ] {
                if let Some(imp) = imp_opt
                    && separate::is_binary_column(
                        env.model.problem,
                        env.relaxation.col_sides,
                        imp.column,
                    )
                    && imp.column != rec.antecedent
                {
                    let forbidden_other = match (imp.side, imp.value) {
                        (domain::Side::Upper, 0) => Some(graph::LiteralPolarity::Positive),
                        (domain::Side::Lower, 1) => Some(graph::LiteralPolarity::Negative),
                        _ => None,
                    };
                    if let Some(pol_other) = forbidden_other {
                        out.add_clique(
                            vec![
                                graph::BinaryLiteral::new(rec.antecedent, pol_ant),
                                graph::BinaryLiteral::new(imp.column, pol_other),
                            ],
                            rec.support_row,
                            rec.validity,
                        );
                    }
                }
            }
        }

        // 3. Extract 2-literal / packing cliques from unit or 2-term binary bases when structure
        // table was not pre-populated for those rows.
        for base in bases {
            if let Some((lits, row_id)) = extract_binary_packing(env, base) {
                out.add_clique(lits, row_id, base.validity);
            }
        }

        for list in out.adj.values_mut() {
            list.sort_by_key(|edge| edge.neighbor);
            list.dedup_by_key(|edge| edge.neighbor);
        }

        out
    }

    fn add_clique(
        &mut self,
        mut members: Vec<graph::BinaryLiteral>,
        support_row: Option<model_row::Id>,
        scope: validity::Validity,
    ) {
        members.sort();
        members.dedup();
        if members.len() < 2 {
            return;
        }
        // Only index pairwise edges for moderately sized cliques to avoid O(n^2) blowup.
        if members.len() <= 64 {
            for (i, &u) in members.iter().enumerate() {
                for &v in members.iter().skip(i + 1) {
                    if u.column == v.column {
                        continue;
                    }
                    self.adj.entry(u).or_default().push(ConflictEdge {
                        neighbor: v,
                        validity: scope,
                    });
                    self.adj.entry(v).or_default().push(ConflictEdge {
                        neighbor: u,
                        validity: scope,
                    });
                }
            }
        }
        self.cliques.push((members, support_row, scope));
    }

    fn edge_between(
        &self,
        u: graph::BinaryLiteral,
        v: graph::BinaryLiteral,
    ) -> Option<&ConflictEdge> {
        let list = self.adj.get(&u)?;
        let pos = list.binary_search_by_key(&v, |e| e.neighbor).ok()?;

        list.get(pos)
    }

    fn literals(&self) -> impl Iterator<Item = graph::BinaryLiteral> + '_ {
        self.adj.keys().copied()
    }
}

/// Separates violated clique and odd-cycle inequalities over [`milp_lp::structure::Structure`] and
/// binary packing bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let graph = ConflictAdj::from_structure_and_bases(env, bases);
    let mut work = u64::try_from(graph.cliques.len()).unwrap_or(0);
    let mut cuts = Vec::new();
    let mut seen_cuts: BTreeSet<(Vec<graph::BinaryLiteral>, i128)> = BTreeSet::new();

    // Pass 1: direct cliques stored in `Structure::cliques` and bases.
    for (members, support_row, scope) in &graph.cliques {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        let sum: f64 = members
            .iter()
            .map(|&lit| separate::literal_value(lit, env.relaxation.point))
            .sum();
        if sum > 1.0 + VIOLATION_EPS {
            let mut sorted = members.clone();
            sorted.sort();
            if seen_cuts.insert((sorted.clone(), 1))
                && let Some(cut) = build_clique_cut(env, &sorted, *support_row, *scope)
            {
                cuts.push(cut);
            }
        }
    }

    // Pass 2: greedily grow maximal cliques from highest fractional literal pairs.
    let mut candidates: Vec<(graph::BinaryLiteral, f64)> = graph
        .literals()
        .map(|lit| (lit, separate::literal_value(lit, env.relaxation.point)))
        .filter(|&(_, v)| v > VIOLATION_EPS)
        .collect();
    candidates.sort_by(|l, r| r.1.total_cmp(&l.1).then_with(|| l.0.cmp(&r.0)));
    candidates.truncate(MAX_CANDIDATE_LITERALS);

    let mut seed_edges: Vec<(
        f64,
        graph::BinaryLiteral,
        graph::BinaryLiteral,
        validity::Validity,
    )> = Vec::new();
    for (i, &(u, val_u)) in candidates.iter().enumerate() {
        for &(v, val_v) in candidates.iter().skip(i + 1) {
            work = work.saturating_add(1);
            if work >= env.control.budget {
                break;
            }
            if let Some(edge) = graph.edge_between(u, v)
                && let Some(joined) = env.scope.validity.join(edge.validity)
            {
                seed_edges.push((val_u + val_v, u, v, joined));
            }
        }
        if work >= env.control.budget {
            break;
        }
    }
    seed_edges.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    for (_, u, v, start_scope) in seed_edges.into_iter().take(MAX_STARTS) {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        let mut clique = vec![u, v];
        let mut scope = start_scope;
        let mut sum = separate::literal_value(u, env.relaxation.point)
            + separate::literal_value(v, env.relaxation.point);

        for &(cand, cand_val) in &candidates {
            if env.is_cancelled() || work >= env.control.budget {
                break;
            }
            if cand == u || cand == v {
                continue;
            }
            work = work.saturating_add(u64::try_from(clique.len()).unwrap_or(1));
            let mut next_scope = scope;
            let fits = clique.iter().all(|&member| {
                if let Some(edge) = graph.edge_between(member, cand)
                    && let Some(joined) = next_scope.join(edge.validity)
                {
                    next_scope = joined;
                    true
                } else {
                    false
                }
            });
            if fits {
                clique.push(cand);
                scope = next_scope;
                sum += cand_val;
            }
        }

        if sum > 1.0 + VIOLATION_EPS {
            clique.sort();
            if seen_cuts.insert((clique.clone(), 1))
                && let Some(cut) = build_clique_cut(env, &clique, None, scope)
            {
                cuts.push(cut);
            }
        }
    }

    // Pass 3: separate violated odd-cycle cuts via shortest-path BFS on the bipartite double cover.
    let odd_cuts = separate_odd_cycles(env, &graph, &candidates, &mut seen_cuts, &mut work);
    cuts.extend(odd_cuts);

    separate::SeparationResult::completed(cuts, work)
}

fn separate_odd_cycles(
    env: &separate::SeparationEnv<'_>,
    graph: &ConflictAdj,
    candidates: &[(graph::BinaryLiteral, f64)],
    seen_cuts: &mut BTreeSet<(Vec<graph::BinaryLiteral>, i128)>,
    work: &mut u64,
) -> Vec<cut::Cut> {
    let mut cuts = Vec::new();
    let frac_seeds: Vec<graph::BinaryLiteral> = candidates
        .iter()
        .filter(|&&(_, v)| v > 0.1 && v < 0.9)
        .map(|&(lit, _)| lit)
        .take(MAX_ODD_CYCLE_SEEDS)
        .collect();

    for start in frac_seeds {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        // Bipartite double-cover BFS for shortest odd cycle starting and ending at `start`:
        // state = (literal, parity: 0 = even distance from start, 1 = odd distance from start).
        let mut parent: BTreeMap<(graph::BinaryLiteral, u8), (graph::BinaryLiteral, u8)> =
            BTreeMap::new();
        let mut depth_map: BTreeMap<(graph::BinaryLiteral, u8), usize> = BTreeMap::new();
        let mut queue = VecDeque::new();
        depth_map.insert((start, 0), 0);
        queue.push_back((start, 0_u8));

        let mut found_cycle: Option<Vec<graph::BinaryLiteral>> = None;
        while let Some((curr, parity)) = queue.pop_front() {
            if *work >= env.control.budget {
                break;
            }
            let curr_depth = depth_map.get(&(curr, parity)).copied().unwrap_or(0);
            if curr_depth >= 9 {
                continue;
            }
            let next_parity = 1_u8.saturating_sub(parity);
            let Some(neighbors) = graph.adj.get(&curr) else {
                continue;
            };
            for edge in neighbors {
                *work = work.saturating_add(1);
                let next_lit = edge.neighbor;
                let next_val = separate::literal_value(next_lit, env.relaxation.point);
                let curr_val = separate::literal_value(curr, env.relaxation.point);
                // Only traverse tight or near-tight conflict edges (`x_u + x_v >= 0.75`).
                if curr_val + next_val < 0.75 {
                    continue;
                }
                if next_lit == start && next_parity == 1 && curr_depth >= 2 {
                    // Reconstruct odd cycle from `curr` back to `start`.
                    let mut cycle = vec![curr];
                    let mut cursor = (curr, parity);
                    while let Some(&prev) = parent.get(&cursor) {
                        if prev.0 != start {
                            cycle.push(prev.0);
                        }
                        cursor = prev;
                    }
                    cycle.push(start);
                    if cycle.len() % 2 == 1 && cycle.len() >= 3 {
                        found_cycle = Some(cycle);
                        break;
                    }
                }
                if next_lit == start {
                    continue;
                }
                if let std::collections::btree_map::Entry::Vacant(e) =
                    depth_map.entry((next_lit, next_parity))
                {
                    e.insert(curr_depth + 1);
                    parent.insert((next_lit, next_parity), (curr, parity));
                    queue.push_back((next_lit, next_parity));
                }
            }
            if found_cycle.is_some() {
                break;
            }
        }

        if let Some(mut cycle) = found_cycle {
            // Verify distinct vertices and check violation `sum(l) > (|C| - 1) / 2`.
            let uniq: BTreeSet<graph::BinaryLiteral> = cycle.iter().copied().collect();
            if uniq.len() != cycle.len() {
                continue;
            }
            let sum: f64 = cycle
                .iter()
                .map(|&lit| separate::literal_value(lit, env.relaxation.point))
                .sum();
            let rhs = i128::try_from((cycle.len().saturating_sub(1)) / 2).unwrap_or(0);
            if sum > (rhs as f64) + VIOLATION_EPS {
                // Verify all cycle edges have compatible validity and join them.
                let mut scope = env.scope.validity;
                let mut valid_edges = true;
                for idx in 0..cycle.len() {
                    let u = cycle.get(idx).copied();
                    let v = cycle.get((idx + 1) % cycle.len()).copied();
                    if let (Some(u), Some(v)) = (u, v)
                        && let Some(edge) = graph.edge_between(u, v)
                        && let Some(joined) = scope.join(edge.validity)
                    {
                        scope = joined;
                    } else {
                        valid_edges = false;
                        break;
                    }
                }
                if !valid_edges {
                    continue;
                }
                cycle.sort();
                if seen_cuts.insert((cycle.clone(), rhs))
                    && let Some(cut) = build_odd_cycle_cut(env, &cycle, rhs, scope)
                {
                    cuts.push(cut);
                }
            }
        }
    }

    cuts
}

fn build_clique_cut(
    env: &separate::SeparationEnv<'_>,
    clique: &[graph::BinaryLiteral],
    support_row: Option<model_row::Id>,
    scope: validity::Validity,
) -> Option<cut::Cut> {
    let mut restored = Vec::with_capacity(clique.len());
    let mut upper = 1_i128;
    let mut col_premises = Vec::new();
    for &lit in clique {
        let (term, constant) = separate::literal_restore(lit, 1)?;
        upper = upper.checked_sub(constant)?;
        if lit.polarity == graph::LiteralPolarity::Negative {
            col_premises.push((
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                1_i128,
            ));
        }
        restored.push(term);
    }
    let deriv = exact::Derivation::new(restored, upper)?;
    let row_premises = support_row
        .map(|row| vec![(cut::RowPremise::problem(row, domain::Side::Upper, 1, 1), 1)])
        .unwrap_or_default();
    let proof = cut::CutProof::combined(
        scope,
        cut::CombinedProof::new(
            row_premises,
            col_premises,
            1,
            cut::RoundMode::IntegerRounded,
        ),
    );

    deriv.into_cut(
        cut::SeparatorSlot::Clique,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )
}

fn build_odd_cycle_cut(
    env: &separate::SeparationEnv<'_>,
    cycle: &[graph::BinaryLiteral],
    rhs: i128,
    scope: validity::Validity,
) -> Option<cut::Cut> {
    let mut restored = Vec::with_capacity(cycle.len());
    let mut upper = rhs;
    let mut col_premises = Vec::new();
    for &lit in cycle {
        let (term, constant) = separate::literal_restore(lit, 1)?;
        upper = upper.checked_sub(constant)?;
        if lit.polarity == graph::LiteralPolarity::Negative {
            col_premises.push((
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                1_i128,
            ));
        }
        restored.push(term);
    }
    let deriv = exact::Derivation::new(restored, upper)?;
    let proof = cut::CutProof::combined(
        scope,
        cut::CombinedProof::new(Vec::new(), col_premises, 2, cut::RoundMode::IntegerRounded),
    );

    deriv.into_cut(
        cut::SeparatorSlot::Clique,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )
}

fn extract_binary_packing(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Option<(Vec<graph::BinaryLiteral>, Option<model_row::Id>)> {
    if base.derivation.len() < 2 {
        return None;
    }
    let mut lits = Vec::with_capacity(base.derivation.len());
    let mut rhs = base.derivation.upper();
    for (col, coeff) in base.derivation.terms() {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            return None;
        }
        if coeff == 1 {
            lits.push(graph::BinaryLiteral::new(
                col,
                graph::LiteralPolarity::Positive,
            ));
        } else if coeff == -1 {
            rhs = rhs.checked_add(1)?;
            lits.push(graph::BinaryLiteral::new(
                col,
                graph::LiteralPolarity::Negative,
            ));
        } else {
            return None;
        }
    }
    if rhs != 1 {
        return None;
    }
    let row_id = match base.rows.first() {
        Some((cut::RowPremise::Problem { row, .. }, _)) => Some(*row),
        _ => None,
    };

    Some((lits, row_id))
}
