//! Odd-cycle separation and exact proof-carrying clique/cycle cut construction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use super::graph;
use crate::{env as separate, exact};

pub(super) fn separate_odd_cycles(
    env: &separate::SeparationEnv<'_>,
    graph: &graph::ConflictAdj,
    candidates: &[(structure::BinaryLiteral, f64, &[u32])],
    min_viol: f64,
    min_eff: f64,
    seen_cuts: &mut BTreeMap<i128, BTreeSet<Vec<structure::BinaryLiteral>>>,
    work: &mut u64,
) -> Vec<cut::Cut> {
    let mut cuts = Vec::new();
    let frac_seeds: Vec<structure::BinaryLiteral> = candidates
        .iter()
        .filter(|&&(_, v, _)| v > 0.1 && v < 0.9)
        .map(|&(lit, _, _)| lit)
        .collect();

    let mut parent: BTreeMap<(structure::BinaryLiteral, u8), (structure::BinaryLiteral, u8)> =
        BTreeMap::new();
    let mut depth_map: BTreeMap<(structure::BinaryLiteral, u8), usize> = BTreeMap::new();
    let mut queue = VecDeque::new();
    let mut visited_nbrs: BTreeSet<structure::BinaryLiteral> = BTreeSet::new();

    for start in frac_seeds {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        // Bipartite double-cover BFS for shortest odd cycle starting and ending at `start`:
        // state = (literal, parity: 0 = even distance from start, 1 = odd distance from start).
        parent.clear();
        depth_map.clear();
        queue.clear();
        depth_map.insert((start, 0), 0);
        queue.push_back((start, 0_u8));

        let mut found_cycle: Option<Vec<structure::BinaryLiteral>> = None;
        while let Some((curr, parity)) = queue.pop_front() {
            if *work >= env.control.budget || env.is_cancelled() {
                break;
            }
            let curr_depth = depth_map.get(&(curr, parity)).copied().unwrap_or(0);
            let next_parity = 1_u8.saturating_sub(parity);
            let Some(clique_ids) = graph.lit_to_cliques.get(&curr) else {
                continue;
            };
            let curr_val = separate::literal_value(curr, env.relaxation.point);
            visited_nbrs.clear();
            for &c_idx in clique_ids {
                if *work >= env.control.budget || env.is_cancelled() {
                    break;
                }
                let Some(clique) = graph.cliques.get(c_idx as usize) else {
                    continue;
                };
                for &next_lit in &clique.members {
                    if *work >= env.control.budget || env.is_cancelled() {
                        break;
                    }
                    if next_lit.column == curr.column || !visited_nbrs.insert(next_lit) {
                        continue;
                    }
                    *work = work.saturating_add(1);
                    let next_val = separate::literal_value(next_lit, env.relaxation.point);
                    // Only traverse tight or near-tight conflict edges (`x_u + x_v >= 0.75`).
                    if curr_val + next_val < 0.75 {
                        continue;
                    }
                    if next_lit == start && next_parity == 1 && curr_depth >= 2 {
                        let mut cycle = vec![curr];
                        let mut cursor = (curr, parity);
                        while let Some(&prev) = parent.get(&cursor) {
                            if prev.0 != start {
                                cycle.push(prev.0);
                            }
                            cursor = prev;
                        }
                        cycle.push(start);
                        if !cycle.len().is_multiple_of(2) && cycle.len() >= 3 {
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
            if found_cycle.is_some() {
                break;
            }
        }

        if let Some(mut cycle) = found_cycle {
            let uniq: BTreeSet<structure::BinaryLiteral> = cycle.iter().copied().collect();
            if uniq.len() != cycle.len() {
                continue;
            }
            let sum: f64 = cycle
                .iter()
                .map(|&lit| separate::literal_value(lit, env.relaxation.point))
                .sum();
            let rhs = i128::try_from((cycle.len().saturating_sub(1)) / 2).unwrap_or(0);
            if sum > (rhs as f64) + min_viol {
                let mut scope = env.scope.validity;
                let mut row_premises: Vec<(cp::RowPremise, i128)> = Vec::new();
                let mut valid_edges = true;
                for idx in 0..cycle.len() {
                    let u = cycle.get(idx).copied();
                    let v = cycle.get((idx + 1) % cycle.len()).copied();
                    if let (Some(u), Some(v)) = (u, v)
                        && let Some(edge) = graph.edge_between(u, v)
                        && let edge_rows = graph.edge_rows(edge)
                        && (!env.is_certified_vipr() || !edge_rows.is_empty())
                        && let Some(joined) =
                            separate::join_validity(scope, edge.validity, env.scope.lineage)
                    {
                        scope = joined;
                        for &(premise, mult) in edge_rows {
                            if !accumulate_row_premise(&mut row_premises, premise, mult) {
                                valid_edges = false;
                                break;
                            }
                        }
                        if !valid_edges {
                            break;
                        }
                    } else {
                        valid_edges = false;
                        break;
                    }
                }
                if !valid_edges {
                    continue;
                }
                cycle.sort();
                if !seen_cuts
                    .get(&rhs)
                    .is_some_and(|set| set.contains(cycle.as_slice()))
                {
                    let cut_opt =
                        build_odd_cycle_cut(env, &cycle, row_premises, rhs, scope, min_eff);
                    seen_cuts.entry(rhs).or_default().insert(cycle);
                    if let Some(cut_obj) = cut_opt {
                        cuts.push(cut_obj);
                    }
                }
            }
        }
    }

    cuts
}

fn accumulate_row_premise(
    rows: &mut Vec<(cp::RowPremise, i128)>,
    premise: cp::RowPremise,
    mult: i128,
) -> bool {
    for (existing, weight) in rows.iter_mut() {
        if *existing == premise {
            let Some(sum) = weight.checked_add(mult) else {
                return false;
            };
            *weight = sum;
            return true;
        }
    }
    rows.push((premise, mult));
    true
}

pub(super) fn shared_clique_rows(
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

pub(super) fn build_triangle_clique_cut(
    env: &separate::SeparationEnv<'_>,
    lits: &[structure::BinaryLiteral],
    graph: &graph::ConflictAdj,
    min_eff: f64,
) -> Option<cut::Cut> {
    let a = *lits.first()?;
    let b = *lits.get(1)?;
    let c = *lits.get(2)?;
    if lits.len() != 3 {
        return None;
    }
    let e_ab = graph.edge_between(a, b)?;
    let e_ac = graph.edge_between(a, c)?;
    let e_bc = graph.edge_between(b, c)?;
    let r_ab = graph.edge_rows(e_ab);
    let r_ac = graph.edge_rows(e_ac);
    let r_bc = graph.edge_rows(e_bc);
    if env.is_certified_vipr() && (r_ab.is_empty() || r_ac.is_empty() || r_bc.is_empty()) {
        return None;
    }

    let v01 = separate::join_validity(env.scope.validity, e_ab.validity, env.scope.lineage)?;
    let v02 = separate::join_validity(v01, e_ac.validity, env.scope.lineage)?;
    let validity = separate::join_validity(v02, e_bc.validity, env.scope.lineage)?;

    let mut row_premises = Vec::new();
    for rows in [r_ab, r_ac, r_bc] {
        for &(premise, mult) in rows {
            if !accumulate_row_premise(&mut row_premises, premise, mult) {
                return None;
            }
        }
    }

    let mut raw_terms = Vec::with_capacity(3);
    let mut col_premises = Vec::new();
    let mut upper = 1_i128;

    for lit in [a, b, c] {
        let ((col, coeff), cnst) = separate::literal_restore(lit, 1)?;
        raw_terms.push((col, coeff));
        upper = upper.checked_sub(cnst)?;
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg {
            col_premises.push((cp::ColumnPremise::new(col, domain::Side::Upper, 1), 2));
        }
        separate::push_local_binary_premises(env.model.problem, col, true, 2, &mut col_premises);
    }

    let deriv = exact::Derivation::raw_exact(raw_terms, upper)?;
    let proof = cp::CutProof::combined(
        env.scope.guard(validity),
        cp::CombinedProof::new(row_premises, col_premises, 2, cp::RoundMode::IntegerRounded),
    );
    let cut_obj = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Clique,
        env,
        separate::BaseSlices::default(),
        proof,
    )?;

    env.relaxation
        .is_separated_by(&cut_obj, min_eff)
        .then_some(cut_obj)
}

pub(super) struct CliqueProofSpec<'a> {
    pub(super) rows: &'a [(cp::RowPremise, i128)],
    pub(super) col_premises: &'a [(cp::ColumnPremise, i128)],
    pub(super) divisor: i128,
    pub(super) validity: validity::Validity,
    pub(super) round_mode: cp::RoundMode,
}

pub(super) fn build_clique_cut(
    env: &separate::SeparationEnv<'_>,
    members: &[structure::BinaryLiteral],
    proof_spec: CliqueProofSpec<'_>,
    min_eff: f64,
) -> Option<cut::Cut> {
    if members.len() < 2
        || proof_spec.divisor <= 0
        || (env.is_certified_vipr() && proof_spec.rows.is_empty())
    {
        return None;
    }
    let mut raw_terms = Vec::with_capacity(members.len());
    let mut col_premises = proof_spec.col_premises.to_vec();
    let mut upper = 1_i128;

    for &lit in members {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, lit.column) {
            return None;
        }
        let ((col, coeff), cnst) = separate::literal_restore(lit, 1)?;
        raw_terms.push((col, coeff));
        upper = upper.checked_sub(cnst)?;
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg && proof_spec.col_premises.is_empty() {
            col_premises.push((
                cp::ColumnPremise::new(col, domain::Side::Upper, 1),
                proof_spec.divisor,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            col,
            true,
            proof_spec.divisor,
            &mut col_premises,
        );
    }

    let deriv = exact::Derivation::raw_exact(raw_terms, upper)?;
    let proof = cp::CutProof::combined(
        env.scope.guard(proof_spec.validity),
        cp::CombinedProof::new(
            proof_spec.rows.to_vec(),
            col_premises,
            proof_spec.divisor,
            proof_spec.round_mode,
        ),
    );
    let cut_obj = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Clique,
        env,
        separate::BaseSlices::default(),
        proof,
    )?;

    env.relaxation
        .is_separated_by(&cut_obj, min_eff)
        .then_some(cut_obj)
}

fn build_odd_cycle_cut(
    env: &separate::SeparationEnv<'_>,
    cycle: &[structure::BinaryLiteral],
    row_premises: Vec<(cp::RowPremise, i128)>,
    rhs: i128,
    scope: validity::Validity,
    min_eff: f64,
) -> Option<cut::Cut> {
    if env.is_certified_vipr() && row_premises.is_empty() {
        return None;
    }
    let mut restored = Vec::with_capacity(cycle.len());
    let mut upper = rhs;
    let mut col_premises = Vec::new();
    for &lit in cycle {
        let (term, constant) = separate::literal_restore(lit, 1)?;
        upper = upper.checked_sub(constant)?;
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg {
            col_premises.push((
                cp::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                2,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            lit.column,
            true,
            2,
            &mut col_premises,
        );
        restored.push(term);
    }
    let deriv = exact::Derivation::raw_exact(restored, upper)?;
    let proof = cp::CutProof::combined(
        env.scope.guard(scope),
        cp::CombinedProof::new(row_premises, col_premises, 2, cp::RoundMode::IntegerRounded),
    );
    let cut_obj = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Clique,
        env,
        separate::BaseSlices::default(),
        proof,
    )?;

    env.relaxation
        .is_separated_by(&cut_obj, min_eff)
        .then_some(cut_obj)
}
