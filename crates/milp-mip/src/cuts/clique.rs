//! Violated binary clique, greedy conflict-lifted clique, and odd-cycle inequalities.
//!
//! # References
//!
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical
//!   Programming 5(1):199-215.
//! - Karla L. Hoffman, Manfred W. Padberg (1993). Solving airline crew scheduling problems by
//!   branch-and-cut. Management Science 39(6):657-682.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::space::validity;

use crate::cuts::{cut, exact, separate};
use crate::kernel::structure;

const MIN_VIOL: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
struct ConflictEdge {
    clique_idx: u32,
    validity: validity::Validity,
}

#[derive(Clone, Debug)]
struct IndexedClique {
    members: Vec<structure::BinaryLiteral>,
    rows: Vec<(cut::RowPremise, i128)>,
    linear_rows: Vec<(cut::RowPremise, i128)>,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    divisor: i128,
    validity: validity::Validity,
}

#[derive(Default)]
struct ConflictAdj {
    lit_to_cliques: BTreeMap<structure::BinaryLiteral, Vec<u32>>,
    cliques: Vec<IndexedClique>,
}

impl ConflictAdj {
    fn from_structure_and_bases(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        work: &mut u64,
    ) -> Option<Self> {
        let mut out = Self::default();
        let budget = env.control.budget;
        let lookup = separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases);

        // 1. Ingest cliques from `Structure::cliques` valid at `(env.scope.level, env.scope.lineage)`.
        for rec in env.model.structure.cliques.records() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= budget {
                break;
            }
            *work = work.saturating_add(1);
            if rec.members.len() < 2
                || !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage)
            {
                continue;
            }
            let valid_members: Vec<structure::BinaryLiteral> = rec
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
            if valid_members.len() < 2 {
                continue;
            }
            let mut scope = rec.validity;
            if !valid_members
                .iter()
                .all(|lit| separate::is_global_binary_column(env.model.problem, lit.column))
            {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
            }
            let mut rows = Vec::new();
            if let Some(support_id) = rec.support
                && let Some((sr_rows, sr_val)) =
                    lookup.row_premises_from_support(env, support_id, &valid_members)
                && let Some(joined) = separate::join_validity(scope, sr_val, env.scope.lineage)
            {
                rows = sr_rows;
                scope = joined;
            }
            out.add_clique(valid_members, rows, scope, work);
        }

        // 2. Extract packing cliques (`len >= 2`) from binary bases (stripping fixed binaries and
        //    admitting weighted packings) before implication ingestion so base packing structure
        //    is never starved.
        for base in bases {
            if env.is_cancelled() {
                return None;
            }
            if *work >= budget {
                break;
            }
            if base.derivation.len() < 2 {
                continue;
            }
            if let Some(indexed) = extract_binary_packing(env, base, work) {
                out.push_indexed_clique(indexed, work);
            }
        }

        // 3. Ingest supported binary-to-binary implications from `Structure::implications`,
        //    skipping `support.is_none()` probing observations and capping work at <= 25% of
        //    round budget so Pass 2 lifting and Pass 3 odd cycles retain separation budget.
        let imp_budget = (*work).saturating_add(budget / 4).min(budget);
        for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= imp_budget {
                break;
            }
            if idx.is_multiple_of(16) {
                *work = work.saturating_add(1);
            }
            if edge.support.is_none()
                || !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
            {
                continue;
            }
            let Some((trig_col, trig_on_one)) = separate::edge_implied_binary_trigger(edge) else {
                continue;
            };
            let imp = edge.implied;
            if imp.column == trig_col
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    trig_col,
                )
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    imp.column,
                )
            {
                continue;
            }
            let forbidden_other = match (imp.side, imp.value) {
                (domain::Side::Upper, 0) => Some(structure::BinaryPolarity::One),
                (domain::Side::Lower, 1) => Some(structure::BinaryPolarity::Zero),
                _ => None,
            };
            let Some(pol_other) = forbidden_other else {
                continue;
            };
            let pol_ant = if trig_on_one {
                structure::BinaryPolarity::One
            } else {
                structure::BinaryPolarity::Zero
            };
            let pair = vec![
                structure::BinaryLiteral::new(trig_col, pol_ant),
                structure::BinaryLiteral::new(imp.column, pol_other),
            ];
            let mut scope = edge.validity;
            if !pair
                .iter()
                .all(|lit| separate::is_global_binary_column(env.model.problem, lit.column))
            {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
            }
            let mut rows = Vec::new();
            if let Some(support_id) = edge.support
                && let Some((sr_rows, sr_val)) =
                    lookup.row_premises_from_support(env, support_id, &pair)
                && let Some(joined) = separate::join_validity(scope, sr_val, env.scope.lineage)
            {
                rows = sr_rows;
                scope = joined;
            }
            out.add_clique(pair, rows, scope, work);
        }

        Some(out)
    }

    fn edge_rows(&self, edge: ConflictEdge) -> &[(cut::RowPremise, i128)] {
        self.cliques
            .get(usize::try_from(edge.clique_idx).unwrap_or(usize::MAX))
            .map_or(&[], |c| c.linear_rows.as_slice())
    }

    fn add_clique(
        &mut self,
        members: Vec<structure::BinaryLiteral>,
        rows: Vec<(cut::RowPremise, i128)>,
        scope: validity::Validity,
        work: &mut u64,
    ) {
        let linear_rows = rows.clone();
        self.push_indexed_clique(
            IndexedClique {
                members,
                rows,
                linear_rows,
                col_premises: Vec::new(),
                divisor: 1,
                validity: scope,
            },
            work,
        );
    }

    fn push_indexed_clique(&mut self, mut indexed: IndexedClique, work: &mut u64) {
        indexed.members.sort();
        indexed.members.dedup();
        if indexed.members.len() < 2 {
            return;
        }
        let Ok(clique_idx) = u32::try_from(self.cliques.len()) else {
            return;
        };
        *work = work
            .saturating_add(u64::try_from(indexed.members.len().div_ceil(8).max(1)).unwrap_or(1));
        for &lit in &indexed.members {
            self.lit_to_cliques.entry(lit).or_default().push(clique_idx);
        }
        self.cliques.push(indexed);
    }

    fn edge_between(
        &self,
        u: structure::BinaryLiteral,
        v: structure::BinaryLiteral,
    ) -> Option<ConflictEdge> {
        if u.column == v.column {
            return None;
        }
        let cu = self.lit_to_cliques.get(&u)?;
        let cv = self.lit_to_cliques.get(&v)?;
        let mut i = 0_usize;
        let mut j = 0_usize;
        let mut fallback: Option<u32> = None;
        while let (Some(&ci), Some(&cj)) = (cu.get(i), cv.get(j)) {
            match ci.cmp(&cj) {
                Ordering::Less => i = i.saturating_add(1),
                Ordering::Greater => j = j.saturating_add(1),
                Ordering::Equal => {
                    if let Some(clique) = self.cliques.get(ci as usize) {
                        if !clique.linear_rows.is_empty() {
                            return Some(ConflictEdge {
                                clique_idx: ci,
                                validity: clique.validity,
                            });
                        }
                        if fallback.is_none() {
                            fallback = Some(ci);
                        }
                    }
                    i = i.saturating_add(1);
                    j = j.saturating_add(1);
                }
            }
        }

        fallback.and_then(|ci| {
            self.cliques.get(ci as usize).map(|clique| ConflictEdge {
                clique_idx: ci,
                validity: clique.validity,
            })
        })
    }

    fn literals(&self) -> impl Iterator<Item = structure::BinaryLiteral> + '_ {
        self.lit_to_cliques.keys().copied()
    }
}

/// Separates violated clique, conflict-lifted clique, and odd-cycle cuts over
/// [`structure::Structure`] and binary packing bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let mut work = 0_u64;
    let Some(graph) = ConflictAdj::from_structure_and_bases(env, bases, &mut work) else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };
    let min_eff = env.control.settings.structural.min_efficacy.approximate();
    let min_viol = env
        .control
        .settings
        .structural
        .min_violation
        .approximate()
        .max(MIN_VIOL);

    let mut cuts = Vec::new();
    let mut seen_cuts: BTreeSet<(Vec<structure::BinaryLiteral>, i128)> = BTreeSet::new();

    // Pass 1: direct cliques stored in `Structure::cliques` and binary packing bases.
    for entry in &graph.cliques {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(1);
        let Some(scope) =
            separate::join_validity(env.scope.validity, entry.validity, env.scope.lineage)
        else {
            continue;
        };
        let sum: f64 = entry
            .members
            .iter()
            .map(|&lit| separate::literal_value(lit, env.relaxation.point))
            .sum();
        if sum > 1.0 + min_viol {
            let key = (entry.members.clone(), 1_i128);
            if !seen_cuts.contains(&key)
                && let Some(cut_obj) = build_clique_cut(
                    env,
                    &key.0,
                    CliqueProofSpec {
                        rows: &entry.rows,
                        col_premises: &entry.col_premises,
                        divisor: entry.divisor,
                        validity: scope,
                        round_mode: cut::RoundMode::IntegerRounded,
                    },
                    min_eff,
                )
            {
                seen_cuts.insert(key);
                cuts.push(cut_obj);
            }
        }
    }

    // Pass 2: greedily grow maximal cliques from highest fractional literal pairs via clique incidence.
    let mut candidates: Vec<(structure::BinaryLiteral, f64)> = graph
        .literals()
        .map(|lit| (lit, separate::literal_value(lit, env.relaxation.point)))
        .filter(|&(_, v)| v > min_viol)
        .collect();
    candidates.sort_by(|l, r| r.1.total_cmp(&l.1).then_with(|| l.0.cmp(&r.0)));

    let cand_vals: BTreeMap<structure::BinaryLiteral, f64> = candidates.iter().copied().collect();
    let mut seed_edges: Vec<(
        f64,
        structure::BinaryLiteral,
        structure::BinaryLiteral,
        validity::Validity,
    )> = Vec::new();
    let mut seen_pairs: BTreeSet<(structure::BinaryLiteral, structure::BinaryLiteral)> =
        BTreeSet::new();
    for &(u, val_u) in &candidates {
        if env.is_cancelled() || work >= env.control.budget {
            break;
        }
        let Some(clique_ids) = graph.lit_to_cliques.get(&u) else {
            continue;
        };
        for &c_idx in clique_ids {
            if env.is_cancelled() || work >= env.control.budget {
                break;
            }
            let Some(clique) = graph.cliques.get(c_idx as usize) else {
                continue;
            };
            let Some(joined) =
                separate::join_validity(env.scope.validity, clique.validity, env.scope.lineage)
            else {
                continue;
            };
            for (m_idx, &v) in clique.members.iter().enumerate() {
                if m_idx.is_multiple_of(4) {
                    work = work.saturating_add(1);
                    if work >= env.control.budget || env.is_cancelled() {
                        break;
                    }
                }
                if v <= u || v.column == u.column {
                    continue;
                }
                if let Some(&val_v) = cand_vals.get(&v)
                    && seen_pairs.insert((u, v))
                {
                    seed_edges.push((val_u + val_v, u, v, joined));
                }
            }
        }
    }
    seed_edges.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    for (_, u, v, start_scope) in seed_edges {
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
                if member.column != cand.column
                    && let Some(edge) = graph.edge_between(member, cand)
                    && let Some(joined) =
                        separate::join_validity(next_scope, edge.validity, env.scope.lineage)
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

        if clique.len() >= 3 && sum > 1.0 + min_viol {
            clique.sort();
            let common_rows = shared_clique_rows(&graph, &clique);
            if seen_cuts.insert((clique.clone(), 1)) {
                if !common_rows.is_empty() {
                    if let Some(cut_obj) = build_clique_cut(
                        env,
                        &clique,
                        CliqueProofSpec {
                            rows: &common_rows,
                            col_premises: &[],
                            divisor: 1,
                            validity: scope,
                            round_mode: cut::RoundMode::IntegerRounded,
                        },
                        min_eff,
                    ) {
                        cuts.push(cut_obj);
                    }
                } else if clique.len() == 3 {
                    if let Some(cut_obj) = build_triangle_clique_cut(env, &clique, &graph, min_eff)
                    {
                        cuts.push(cut_obj);
                    }
                } else if !env.is_certified_vipr()
                    && let Some(cut_obj) = build_clique_cut(
                        env,
                        &clique,
                        CliqueProofSpec {
                            rows: &[],
                            col_premises: &[],
                            divisor: 1,
                            validity: scope,
                            round_mode: cut::RoundMode::IntegerRounded,
                        },
                        min_eff,
                    )
                {
                    cuts.push(cut_obj);
                }
            }
        }
    }

    // Pass 3: separate violated odd-cycle cuts via shortest-path BFS on the bipartite double cover.
    if !env.is_cancelled() && work < env.control.budget {
        let odd_cuts = separate_odd_cycles(
            env,
            &graph,
            &candidates,
            min_viol,
            min_eff,
            &mut seen_cuts,
            &mut work,
        );
        cuts.extend(odd_cuts);
    }

    if env.is_cancelled() {
        separate::SeparationResult::cancelled(cuts, work)
    } else {
        separate::SeparationResult::completed(cuts, work)
    }
}

fn separate_odd_cycles(
    env: &separate::SeparationEnv<'_>,
    graph: &ConflictAdj,
    candidates: &[(structure::BinaryLiteral, f64)],
    min_viol: f64,
    min_eff: f64,
    seen_cuts: &mut BTreeSet<(Vec<structure::BinaryLiteral>, i128)>,
    work: &mut u64,
) -> Vec<cut::Cut> {
    let mut cuts = Vec::new();
    let frac_seeds: Vec<structure::BinaryLiteral> = candidates
        .iter()
        .filter(|&&(_, v)| v > 0.1 && v < 0.9)
        .map(|&(lit, _)| lit)
        .collect();

    for start in frac_seeds {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        // Bipartite double-cover BFS for shortest odd cycle starting and ending at `start`:
        // state = (literal, parity: 0 = even distance from start, 1 = odd distance from start).
        let mut parent: BTreeMap<(structure::BinaryLiteral, u8), (structure::BinaryLiteral, u8)> =
            BTreeMap::new();
        let mut depth_map: BTreeMap<(structure::BinaryLiteral, u8), usize> = BTreeMap::new();
        let mut queue = VecDeque::new();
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
            let mut visited_nbrs: BTreeSet<structure::BinaryLiteral> = BTreeSet::new();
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
                let mut row_premises: Vec<(cut::RowPremise, i128)> = Vec::new();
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
                if seen_cuts.insert((cycle.clone(), rhs))
                    && let Some(cut_obj) =
                        build_odd_cycle_cut(env, &cycle, row_premises, rhs, scope, min_eff)
                {
                    cuts.push(cut_obj);
                }
            }
        }
    }

    cuts
}

fn accumulate_row_premise(
    rows: &mut Vec<(cut::RowPremise, i128)>,
    premise: cut::RowPremise,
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

fn shared_clique_rows(
    graph: &ConflictAdj,
    clique: &[structure::BinaryLiteral],
) -> Vec<(cut::RowPremise, i128)> {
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

fn build_triangle_clique_cut(
    env: &separate::SeparationEnv<'_>,
    lits: &[structure::BinaryLiteral],
    graph: &ConflictAdj,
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
            col_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, 1), 2));
        }
        separate::push_local_binary_premises(env.model.problem, col, true, 2, &mut col_premises);
    }

    let deriv = exact::Derivation::new(raw_terms, upper)?;
    let proof = cut::CutProof::combined(
        validity,
        cut::CombinedProof::new(
            row_premises,
            col_premises,
            2,
            cut::RoundMode::IntegerRounded,
        ),
    );
    let cut_obj =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Clique, env, &[], proof)?;
    let eff = cut_obj.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut_obj)
}

struct CliqueProofSpec<'a> {
    rows: &'a [(cut::RowPremise, i128)],
    col_premises: &'a [(cut::ColumnPremise, i128)],
    divisor: i128,
    validity: validity::Validity,
    round_mode: cut::RoundMode,
}

fn build_clique_cut(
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
                cut::ColumnPremise::new(col, domain::Side::Upper, 1),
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

    let deriv = exact::Derivation::new(raw_terms, upper)?;
    let proof = cut::CutProof::combined(
        proof_spec.validity,
        cut::CombinedProof::new(
            proof_spec.rows.to_vec(),
            col_premises,
            proof_spec.divisor,
            proof_spec.round_mode,
        ),
    );
    let cut_obj =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Clique, env, &[], proof)?;
    let eff = cut_obj.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut_obj)
}

fn build_odd_cycle_cut(
    env: &separate::SeparationEnv<'_>,
    cycle: &[structure::BinaryLiteral],
    row_premises: Vec<(cut::RowPremise, i128)>,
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
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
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
    let deriv = exact::Derivation::new(restored, upper)?;
    let proof = cut::CutProof::combined(
        scope,
        cut::CombinedProof::new(
            row_premises,
            col_premises,
            2,
            cut::RoundMode::IntegerRounded,
        ),
    );
    let cut_obj =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Clique, env, &[], proof)?;
    let eff = cut_obj.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut_obj)
}

fn extract_binary_packing(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    work: &mut u64,
) -> Option<IndexedClique> {
    if base.derivation.len() < 2 {
        return None;
    }
    let mut terms = Vec::with_capacity(base.derivation.len());
    let mut col_premises = Vec::new();
    let mut rhs = base.derivation.upper();
    let mut scope = base.validity;
    let mut min_w = i128::MAX;

    for (idx, (col, coeff)) in base.derivation.terms().enumerate() {
        if idx.is_multiple_of(16) {
            *work = work.saturating_add(1);
        }
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
            && (lo == 0 || lo == 1)
        {
            if lo == 1 {
                rhs = rhs.checked_sub(coeff)?;
            }
            let (needed_side, weight) = if coeff > 0 {
                (domain::Side::Lower, coeff)
            } else {
                (domain::Side::Upper, coeff.checked_neg()?)
            };
            if !separate::column_bound_is_global(env.model.problem, col, needed_side, lo) {
                scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
            }
            col_premises.push((cut::ColumnPremise::new(col, needed_side, lo), weight));
            continue;
        }

        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            return None;
        }
        if !separate::is_global_binary_column(env.model.problem, col) {
            scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
        }
        let (lit, w) = if coeff > 0 {
            (
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::One),
                coeff,
            )
        } else {
            let abs_c = coeff.checked_neg()?;
            rhs = rhs.checked_add(abs_c)?;
            (
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::Zero),
                abs_c,
            )
        };
        min_w = min_w.min(w);
        terms.push((lit, w));
    }

    if terms.len() < 2 || min_w <= 0 || rhs < min_w {
        return None;
    }
    if rhs.checked_sub(min_w).is_none_or(|rem| rem >= min_w) {
        return None;
    }

    let mut members = Vec::with_capacity(terms.len());
    for (lit, w) in terms {
        members.push(lit);
        if w > min_w {
            let excess = w - min_w;
            let (side, val) = match lit.polarity {
                structure::BinaryPolarity::One => (domain::Side::Lower, 0),
                structure::BinaryPolarity::Zero => (domain::Side::Upper, 1),
            };
            col_premises.push((cut::ColumnPremise::new(lit.column, side, val), excess));
        }
    }

    let needs_rounding = rhs > min_w;
    let linear_rows = if !needs_rounding {
        if min_w == 1 {
            base.rows.clone()
        } else if let [
            (
                cut::RowPremise::Problem {
                    constraint,
                    side,
                    divisor: 1,
                    ..
                },
                1,
            ),
        ] = base.rows.as_slice()
            && let Ok(div_i64) = i64::try_from(min_w)
        {
            vec![(cut::RowPremise::problem(*constraint, *side, div_i64, 1), 1)]
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    Some(IndexedClique {
        members,
        rows: base.rows.clone(),
        linear_rows,
        col_premises,
        divisor: min_w,
        validity: scope,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};

    use crate::cuts::{clique, cut, exact, separate};
    use crate::kernel::structure;

    #[test]
    fn clique_pass1_joins_node_validity_and_records_local_binary_premises() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let x2 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = pb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let mut stores = structure::Structure::new();
        let l0 = structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One);
        let l1 = structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One);
        let l2 = structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One);
        stores.cliques.insert(structure::CliqueRecord {
            members: vec![l0, l1, l2],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r0),
            validity: prob.validity(),
        });

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides = vec![side, side, side];
        let row_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, 1).unwrap();
        let rside = exact::BoundSides::new(
            row_bounds,
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let row_sides = vec![rside];
        let point = [0.5_f64, 0.4_f64, 0.3_f64];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 4));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 4));
        let mut scope = separate::SeparationScope::root(node_scope, lvl);
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );

        let res = clique::separate(&env, &[]);
        assert_eq!(res.cuts.len(), 1);
        let c = res.cuts.first().expect("clique cut");
        assert_eq!(c.proof().validity(), node_scope);
        let comb = c.proof().as_combined().expect("combined proof");
        assert!(
            comb.rows.iter().any(|(p, _)| matches!(
                p,
                cut::RowPremise::Problem { constraint: cid, .. } if *cid == r0
            )),
            "Pass 1 clique cut must record support row premise r0: {:?}",
            comb.rows
        );
        for col in [x0, x1, x2] {
            assert!(
                comb.columns
                    .iter()
                    .any(|(p, _)| p.column == col && p.side == domain::Side::Upper && p.value == 1),
                "expected local binary Upper(1) premise on {col:?}: {:?}",
                comb.columns
            );
        }
    }

    #[test]
    fn clique_odd_cycle_records_cycle_row_premises_and_node_validity() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..5)
            .map(|_| {
                pb.add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
                    .unwrap()
            })
            .collect();
        let mut rows = Vec::new();
        for i in 0..5 {
            let u = *vars.get(i).unwrap();
            let v = *vars.get((i + 1) % 5).unwrap();
            let r = pb
                .add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
                )
                .unwrap();
            rows.push(r);
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let mut stores = structure::Structure::new();
        for (i, &r) in rows.iter().enumerate() {
            let u = *vars.get(i).unwrap();
            let v = *vars.get((i + 1) % 5).unwrap();
            let lu = structure::BinaryLiteral::new(u, structure::BinaryPolarity::One);
            let lv = structure::BinaryLiteral::new(v, structure::BinaryPolarity::One);
            stores.cliques.insert(structure::CliqueRecord {
                members: vec![lu, lv],
                sense: structure::CliqueSense::AtMostOne,
                support: Some(r),
                validity: prob.validity(),
            });
        }

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides = vec![side; 5];
        let row_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, 1).unwrap();
        let rside = exact::BoundSides::new(
            row_bounds,
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let row_sides = vec![rside; 5];
        let point = [0.45_f64; 5];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 5));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 5));
        let mut scope = separate::SeparationScope::root(node_scope, lvl);
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );

        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, &bases);
        let odd_cut = res
            .cuts
            .iter()
            .find(|c| {
                c.proof()
                    .as_combined()
                    .is_some_and(|comb| comb.divisor == 2 && c.terms().len() == 5)
            })
            .expect("expected violated 5-cycle odd-cycle cut");
        assert_eq!(odd_cut.proof().validity(), node_scope);
        let comb = odd_cut.proof().as_combined().expect("combined proof");
        for &expected_row in &rows {
            assert!(
                comb.rows.iter().any(|(p, _)| matches!(
                    p,
                    cut::RowPremise::Problem { constraint: cid, .. } if *cid == expected_row
                )),
                "odd-cycle cut must include edge row premise {expected_row:?}: {:?}",
                comb.rows
            );
        }
    }

    #[test]
    fn clique_greedy_lifting_emits_arbitrary_k_clique_above_three() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..4).map(|_| pb.add_binary().unwrap()).collect();
        let mut tag = 0_u32;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let u = *vars.get(i).unwrap();
                let v = *vars.get(j).unwrap();
                pb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag = tag.saturating_add(1);
            }
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.45_f64; 4];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, &bases);
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 4 && c.upper() == 1),
            "expected full 4-literal lifted clique cut, got {:?}",
            res.cuts
        );
    }

    #[test]
    fn clique_skips_unsupported_probe_implications_and_preserves_pass2_budget() {
        use crate::cuts::settings;
        use crate::kernel::trail;

        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..4).map(|_| pb.add_binary().unwrap()).collect();
        let extra: Vec<column::Id> = (0..40).map(|_| pb.add_binary().unwrap()).collect();
        let mut tag = 0_u32;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let u = *vars.get(i).unwrap();
                let v = *vars.get(j).unwrap();
                pb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag = tag.saturating_add(1);
            }
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let mut stores = structure::Structure::new();
        // Insert hundreds of unsupported probing observations that would otherwise exhaust a tight budget.
        for (i, &u) in extra.iter().enumerate() {
            for &v in extra.iter().skip(i + 1) {
                stores.implications.insert(structure::ImplicationEdge {
                    trigger: trail::Literal::new(u, domain::Side::Lower, 1),
                    implied: trail::Literal::new(v, domain::Side::Upper, 0),
                    support: None,
                    validity: prob.validity(),
                });
            }
        }
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.45_f64; 4];
        point.extend(vec![0.0_f64; extra.len()]);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            128,
            None,
        ));
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, &bases);
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 4 && c.upper() == 1),
            "expected Pass 2 lifted 4-clique cut despite probing implications, got {:?}",
            res.cuts
        );
    }

    #[test]
    fn clique_indexes_large_cliques_above_64_without_pairwise_cliff() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..80).map(|_| pb.add_binary().unwrap()).collect();
        let r0 = pb
            .add_linear_domain(
                vars.iter().map(|&c| (c, 1)).collect(),
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let mut stores = structure::Structure::new();
        stores.cliques.insert(structure::CliqueRecord {
            members: vars
                .iter()
                .map(|&c| structure::BinaryLiteral::new(c, structure::BinaryPolarity::One))
                .collect(),
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r0),
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = vec![0.05_f64; 80];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let res = clique::separate(&env, &[]);
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 80 && c.upper() == 1),
            "expected 80-member clique cut via O(|C|) incidence indexing"
        );
    }

    #[test]
    fn clique_strips_fixed_binaries_across_all_signs_and_values() {
        // Test all 4 (v, coeff_sign) cases on a fixed column x_f alongside unfixed binaries x0, x1:
        // Case A: v = 0, coeff = +3 -> 3*x_f + x0 + x1 <= 1 (needs Lower(0) wt 3 -> global)
        // Case B: v = 0, coeff = -3 -> -3*x_f + x0 + x1 <= 1 (needs Upper(0) wt 3 -> local)
        // Case C: v = 1, coeff = +3 -> 3*x_f + x0 + x1 <= 4 (needs Lower(1) wt 3 -> local)
        // Case D: v = 1, coeff = -3 -> -3*x_f + x0 + x1 <= -2 (needs Upper(1) wt 3 -> global)
        let cases = [
            (0_i64, 3_i64, 1_i64, domain::Side::Lower),
            (0_i64, -3_i64, 1_i64, domain::Side::Upper),
            (1_i64, 3_i64, 4_i64, domain::Side::Lower),
            (1_i64, -3_i64, -2_i64, domain::Side::Upper),
        ];

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let bin_side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 4));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 4));

        for (fix_val, fix_coeff, rhs, expected_side) in cases {
            let mut pb = builder::Builder::new();
            let xf = pb.add_binary().unwrap();
            let x0 = pb.add_binary().unwrap();
            let x1 = pb.add_binary().unwrap();
            pb.add_linear_domain(
                vec![(xf, fix_coeff), (x0, 1), (x1, 1)],
                domain::Range::AtMost(rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let lvl = pb
                .add_level(
                    objective::Sense::Minimize,
                    [(x0, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = pb.build().unwrap();
            let stores = structure::Structure::new();

            let fix_bounds = domain::Bounds::new(fix_val, fix_val).unwrap();
            let fix_side = exact::BoundSides::new(
                fix_bounds,
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
            let col_sides = vec![fix_side, bin_side, bin_side];
            let row_sides = exact::read_row_bound_sides(&prob);
            let point = [fix_val as f64, 0.7_f64, 0.7_f64];
            let scope = separate::SeparationScope::root(node_scope, lvl).with_lineage(Some(&lin));
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &stores),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                scope,
            );
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let res = clique::separate(&env, &bases);
            assert_eq!(
                res.cuts.len(),
                1,
                "expected 1 packing cut for (v={fix_val}, c={fix_coeff})"
            );
            let c = res.cuts.first().unwrap();
            assert_eq!(c.terms(), &[(x0, 1), (x1, 1)]);
            assert_eq!(c.upper(), 1);
            assert_eq!(c.validity(), node_scope);
            let comb = c.proof().as_combined().unwrap();
            assert_eq!(comb.divisor, 1);
            assert!(
                comb.columns.iter().any(|&(p, w)| {
                    p.column == xf && p.side == expected_side && p.value == fix_val && w == 3
                }),
                "missing expected premise ({expected_side:?}, {fix_val}, 3) in {:?}",
                comb.columns
            );
        }
    }

    #[test]
    fn clique_extracts_weighted_and_equal_coeff_packings_across_k_2_3_4() {
        for k in 2_usize..=4 {
            // Equal-coeff rounded packing: 2 * sum x_j <= 3 (K = 2, 3, 4) -> sum x_j <= 1.
            let mut pb_eq = builder::Builder::new();
            let vars_eq: Vec<column::Id> = (0..k).map(|_| pb_eq.add_binary().unwrap()).collect();
            pb_eq
                .add_linear_domain(
                    vars_eq.iter().map(|&c| (c, 2)).collect(),
                    domain::Range::AtMost(3),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let lvl_eq = pb_eq
                .add_level(
                    objective::Sense::Minimize,
                    [(*vars_eq.first().unwrap(), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob_eq = pb_eq.build().unwrap();
            let stores_eq = structure::Structure::new();
            let col_sides_eq = exact::read_col_bound_sides(&prob_eq);
            let row_sides_eq = exact::read_row_bound_sides(&prob_eq);
            let point_eq = vec![0.7_f64; k];
            let env_eq = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob_eq, &stores_eq),
                separate::RelaxationState::new(&col_sides_eq, &row_sides_eq, &point_eq),
                separate::SeparationScope::root(prob_eq.validity(), lvl_eq),
            );
            let bases_eq =
                separate::collect_base_inequalities(&prob_eq, &row_sides_eq, prob_eq.validity());
            let res_eq = clique::separate(&env_eq, &bases_eq);
            let eq_cut = res_eq
                .cuts
                .iter()
                .find(|c| c.terms().len() == k && c.upper() == 1)
                .expect("expected equal-coeff rounded packing cut");
            assert_eq!(eq_cut.proof().as_combined().unwrap().divisor, 2);

            // Unequal-weight packing with negative term:
            // 3*x0 - 4*x1 + 5*x2 + ... <= 1 (normalized: 3*x0 + 4*(1-x1) + 5*x2 + ... <= 5, min_w=3, 3 <= 5 < 6)
            // -> x0 + (1 - x1) + x2 + ... <= 1 => x0 - x1 + x2 + ... <= 0.
            let mut pb_wt = builder::Builder::new();
            let vars_wt: Vec<column::Id> = (0..k).map(|_| pb_wt.add_binary().unwrap()).collect();
            let mut row_terms = Vec::with_capacity(k);
            let mut pt_wt = Vec::with_capacity(k);
            for (idx, &col) in vars_wt.iter().enumerate() {
                let mag = i64::try_from(idx + 3).unwrap();
                if idx == 1 {
                    row_terms.push((col, -mag));
                    pt_wt.push(0.2_f64);
                } else {
                    row_terms.push((col, mag));
                    pt_wt.push(0.8_f64);
                }
            }
            pb_wt
                .add_linear_domain(
                    row_terms,
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let lvl_wt = pb_wt
                .add_level(
                    objective::Sense::Minimize,
                    [(*vars_wt.first().unwrap(), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob_wt = pb_wt.build().unwrap();
            let stores_wt = structure::Structure::new();
            let col_sides_wt = exact::read_col_bound_sides(&prob_wt);
            let row_sides_wt = exact::read_row_bound_sides(&prob_wt);
            let env_wt = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob_wt, &stores_wt),
                separate::RelaxationState::new(&col_sides_wt, &row_sides_wt, &pt_wt),
                separate::SeparationScope::root(prob_wt.validity(), lvl_wt),
            );
            let bases_wt =
                separate::collect_base_inequalities(&prob_wt, &row_sides_wt, prob_wt.validity());
            let res_wt = clique::separate(&env_wt, &bases_wt);
            let wt_cut = res_wt
                .cuts
                .iter()
                .find(|c| c.terms().len() == k && c.upper() == 0)
                .expect("expected weighted complemented packing cut");
            assert_eq!(wt_cut.proof().as_combined().unwrap().divisor, 3);
        }

        // Rejection check: rhs == 2 * min_w (2*x0 + 3*x1 <= 4) is not a valid clique (x0=1, x1=0.. wait 2*x0+2*x1<=4 is feasible at (1,1)).
        let mut pb_rej = builder::Builder::new();
        let x0 = pb_rej.add_binary().unwrap();
        let x1 = pb_rej.add_binary().unwrap();
        pb_rej
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(4),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl_rej = pb_rej
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob_rej = pb_rej.build().unwrap();
        let stores_rej = structure::Structure::new();
        let col_sides_rej = exact::read_col_bound_sides(&prob_rej);
        let row_sides_rej = exact::read_row_bound_sides(&prob_rej);
        let pt_rej = [0.9_f64, 0.9_f64];
        let env_rej = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_rej, &stores_rej),
            separate::RelaxationState::new(&col_sides_rej, &row_sides_rej, &pt_rej),
            separate::SeparationScope::root(prob_rej.validity(), lvl_rej),
        );
        let bases_rej =
            separate::collect_base_inequalities(&prob_rej, &row_sides_rej, prob_rej.validity());
        let res_rej = clique::separate(&env_rej, &bases_rej);
        assert!(res_rej.cuts.is_empty());
    }

    #[cfg(feature = "vipr")]
    #[test]
    fn vipr_tree_fixed_binary_and_weighted_packings_pass_checker() {
        use milp_core::clock;
        use milp_exact::number;
        use milp_format::vipr as format_vipr;

        use crate::cert::{self, leaf as cert_leaf};
        use crate::policy;

        // 1. Tree-node fixed binaries (v=0 with coeff<0 on one branch, v=1 with coeff>0 on the other)
        // plus weighted packing cuts on both nodes, verified by VIPR checker.
        // min x0 + x1 + x2
        // s.t.
        //   r0: -3*xf + 2*x0 + 3*x1 <= 3   (at xf = 0 -> 2*x0 + 3*x1 <= 3 -> x0 + x1 <= 1;
        //                                   at xf = 1 -> 2*x0 + 3*x1 <= 6, not packing)
        //   r1:  3*xf + 2*x0 + 3*x1 <= 6   (at xf = 1 -> 2*x0 + 3*x1 <= 3 -> x0 + x1 <= 1)
        //   r2:  x0 + x1 + x2 >= 2
        let mut pb = builder::Builder::new();
        let xf = pb.add_binary().unwrap();
        let x0 = pb.add_binary().unwrap();
        let x1 = pb.add_binary().unwrap();
        let x2 = pb.add_binary().unwrap();
        let r0 = pb
            .add_linear_domain(
                vec![(xf, -3), (x0, 2), (x1, 3)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let r1 = pb
            .add_linear_domain(
                vec![(xf, 3), (x0, 2), (x1, 3)],
                domain::Range::AtMost(6),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        let r2 = pb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtLeast(2),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1), (x1, 1), (x2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

        let mip_pol = policy::MipPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut recorder = cert::ViprRecorder::new(&prob, lvl, &mip_pol, 1 << 20).unwrap();
        let r_id = cert::root_node_id();
        let n_lo = space_node::NodeId::new(0, 1);
        let n_hi = space_node::NodeId::new(0, 2);
        let root_lin = space_node::Lineage::root(r_id);
        let lin_lo = space_node::Lineage::below(&root_lin, n_lo);
        let lin_hi = space_node::Lineage::below(&root_lin, n_hi);

        let inc_val = number::Rational::new(2, 1).unwrap();
        recorder.assume_gridded_cutoff(&inc_val).unwrap();
        recorder.record_branch(r_id, xf, 0, n_lo, n_hi).unwrap();
        let snapshot = recorder
            .snapshot_for_nodes(&[
                (clock::WorkerId::new(0), Some(n_lo)),
                (clock::WorkerId::new(1), Some(n_hi)),
            ])
            .unwrap();

        let bin_side = exact::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );

        // Node n_lo (xf == 0): separate cut from r0 (-3*xf + 2*x0 + 3*x1 <= 3).
        let lo_fix = exact::BoundSides::new(
            domain::Bounds::new(0, 0).unwrap(),
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides_lo = vec![lo_fix, bin_side, bin_side, bin_side];
        let pt_lo = [0.0, 0.7, 0.7, 0.6];
        let scope_lo = separate::SeparationScope::root(validity::Validity::below(n_lo), lvl)
            .with_lineage(Some(&lin_lo));
        let env_lo = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides_lo, &row_sides, &pt_lo),
            scope_lo,
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let cuts_lo = clique::separate(&env_lo, &bases).cuts;
        assert_eq!(cuts_lo.len(), 1);
        let cut_lo = cuts_lo.first().unwrap();
        assert_eq!(cut_lo.terms(), &[(x0, 1), (x1, 1)]);
        assert_eq!(cut_lo.upper(), 1);

        let mut frag_lo = snapshot.start_builder(clock::WorkerId::new(0), Some(n_lo));
        let cut_step_lo = frag_lo.record_cut(n_lo, cut_lo).unwrap();
        let _ = (r0, r1, cut_step_lo);
        let claim_lo = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut frag_lo,
            &prob,
            n_lo,
            lvl,
            &lp_pol,
            None,
            &mut clk,
        )
        .unwrap();
        frag_lo.set_leaf_claim(n_lo, claim_lo).unwrap();

        // Node n_hi (xf == 1): separate cut from r1 (3*xf + 2*x0 + 3*x1 <= 6).
        let hi_fix = exact::BoundSides::new(
            domain::Bounds::new(1, 1).unwrap(),
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides_hi = vec![hi_fix, bin_side, bin_side, bin_side];
        let pt_hi = [1.0, 0.7, 0.7, 0.6];
        let scope_hi = separate::SeparationScope::root(validity::Validity::below(n_hi), lvl)
            .with_lineage(Some(&lin_hi));
        let env_hi = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides_hi, &row_sides, &pt_hi),
            scope_hi,
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let cuts_hi = clique::separate(&env_hi, &bases).cuts;
        assert_eq!(cuts_hi.len(), 1);
        let cut_hi = cuts_hi.first().unwrap();
        assert_eq!(cut_hi.terms(), &[(x0, 1), (x1, 1)]);
        assert_eq!(cut_hi.upper(), 1);

        let mut frag_hi = snapshot.start_builder(clock::WorkerId::new(1), Some(n_hi));
        let _cut_step_hi = frag_hi.record_cut(n_hi, cut_hi).unwrap();
        let claim_hi = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
            &mut frag_hi,
            &prob,
            n_hi,
            lvl,
            &lp_pol,
            None,
            &mut clk,
        )
        .unwrap();
        frag_hi.set_leaf_claim(n_hi, claim_hi).unwrap();
        let _ = r2;

        recorder
            .stitch_fragments(vec![frag_lo.finish(), frag_hi.finish()])
            .unwrap();
        let incumbent = [
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::one(),
        ];
        let emitted = recorder
            .finish_and_emit(Some(&incumbent), Some(&inc_val), None)
            .unwrap();
        let text = String::from_utf8(emitted.bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted,
            "VIPR checker rejected fixed-binary weighted packing proof:\n{text}"
        );
    }

    #[cfg(feature = "vipr")]
    #[test]
    fn vipr_weighted_packings_across_k_2_3_4_and_triangle_pass_checker() {
        use milp_format::vipr as format_vipr;

        use crate::cert::{self, dag};
        use crate::policy;

        // K = 2, 3, 4 weighted & equal-coeff packings (including negative coefficients and
        // unrounded min_w > 1 triangle) checked directly via ProofDag::record_cut + emit_vipr_bytes.
        for k in 2_usize..=4 {
            let mut pb = builder::Builder::new();
            let vars: Vec<column::Id> = (0..k).map(|_| pb.add_binary().unwrap()).collect();
            // Equal-coeff rounded: 2*sum x_j <= 3 (K >= 2)
            pb.add_linear_domain(
                vars.iter().map(|&c| (c, 2)).collect(),
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            // Unequal weighted with negative coeff: 3*x0 - 5*x1 + 4*x2 + ... <= -1
            let mut wt_terms = Vec::with_capacity(k);
            let mut point = Vec::with_capacity(k);
            let mut lb_terms = Vec::with_capacity(k);
            for (idx, &col) in vars.iter().enumerate() {
                if idx == 1 {
                    wt_terms.push((col, -5));
                    lb_terms.push((col, -1));
                    point.push(0.45_f64);
                } else {
                    wt_terms.push((col, i64::try_from(idx + 3).unwrap()));
                    lb_terms.push((col, 1));
                    point.push(0.75_f64);
                }
            }
            pb.add_linear_domain(
                wt_terms,
                domain::Range::AtMost(-1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            // Infeasibility partner: sum l_j >= 2 (i.e. x0 - x1 + x2 + ... >= 1)
            let lb_row = pb
                .add_linear_domain(
                    lb_terms,
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .unwrap();
            let lvl = pb
                .add_level(
                    objective::Sense::Minimize,
                    vars.iter().map(|&c| (c, 1)),
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = pb.build().unwrap();
            let stores = structure::Structure::new();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &stores),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), lvl),
            )
            .with_certified(policy::CertifiedMode::Vipr);
            let res = clique::separate(&env, &bases);
            assert!(
                res.cuts.len() >= 2,
                "expected both equal-coeff and weighted packing cuts for K={k}, got {:?}",
                res.cuts
            );

            let wt_cut = res
                .cuts
                .iter()
                .find(|c| c.terms().len() == k && c.upper() == 0)
                .expect("expected complemented weighted packing cut");
            let mut root_dag = dag::ProofDag::from_problem(&prob, lvl).unwrap();
            let bounds = cert::basis::NodeActiveBounds::from_dag(&root_dag);
            for c in &res.cuts {
                root_dag
                    .record_cut(c, &bounds, dag::StepScope::Global)
                    .unwrap();
            }
            let wt_step = root_dag
                .record_cut(wt_cut, &bounds, dag::StepScope::Global)
                .unwrap();
            let lb_step = root_dag
                .basis()
                .pick_row_axiom_for_side(lb_row.slot(), domain::Side::Lower)
                .unwrap()
                .0;
            let absurd = cert::basis::ProofSink::push_linear(
                &mut root_dag,
                cert::basis::ViprConstraintSpec::absurd(),
                vec![
                    (wt_step, num_rational::BigRational::from_integer(1.into())),
                    (
                        lb_step,
                        num_rational::BigRational::from_integer((-1).into()),
                    ),
                ],
            )
            .unwrap();
            let emitted = cert::emit::emit_vipr_bytes(
                &root_dag,
                Some(&cert::basis::ProvedClaim::Absurd(absurd)),
                None,
                1 << 20,
            )
            .unwrap();
            let text = String::from_utf8(emitted).unwrap();
            assert_eq!(
                format_vipr::checker::Checker::new(&text).check(),
                format_vipr::checker::Verdict::Accepted,
                "VIPR checker rejected K={k} weighted packing proof:\n{text}"
            );
        }

        // Also test Pass 2 triangle combining an unrounded min_w=2 edge (2*x0 + 2*x1 <= 2) with
        // unit edges (x0 + x2 <= 1, x1 + x2 <= 1) vs skipping rounded edge (2*x0 + 2*x1 <= 3) in VIPR.
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().unwrap();
        let x1 = pb.add_binary().unwrap();
        let x2 = pb.add_binary().unwrap();
        let r_ab = pb
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(2),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let r_ac = pb
            .add_linear_domain(
                vec![(x0, 1), (x2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        let r_bc = pb
            .add_linear_domain(
                vec![(x1, 1), (x2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
        let _r_obj_lb = pb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtLeast(2),
                constraint::Origin::Model(constraint::Tag::new(3)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1), (x1, 1), (x2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let pt = [0.45_f64, 0.45_f64, 0.45_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &pt),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let res = clique::separate(&env, &bases);
        let tri_cut = res
            .cuts
            .iter()
            .find(|c| c.terms().len() == 3 && c.upper() == 1)
            .expect("expected Pass 2 triangle cut from 2*x0+2*x1<=2 + unit edges");
        let _ = (r_ab, r_ac, r_bc);

        let mut dag_check = dag::ProofDag::from_problem(&prob, lvl).unwrap();
        let b_check = cert::basis::NodeActiveBounds::from_dag(&dag_check);
        let c_step = dag_check
            .record_cut(tri_cut, &b_check, dag::StepScope::Global)
            .unwrap();
        let obj_row_step = dag_check
            .basis()
            .pick_row_axiom_for_side(_r_obj_lb.slot(), domain::Side::Lower)
            .unwrap()
            .0;
        let absurd = cert::basis::ProofSink::push_linear(
            &mut dag_check,
            cert::basis::ViprConstraintSpec::absurd(),
            vec![
                (c_step, num_rational::BigRational::from_integer(1.into())),
                (
                    obj_row_step,
                    num_rational::BigRational::from_integer((-1).into()),
                ),
            ],
        )
        .unwrap();
        let emitted = cert::emit::emit_vipr_bytes(
            &dag_check,
            Some(&cert::basis::ProvedClaim::Absurd(absurd)),
            None,
            1 << 20,
        )
        .unwrap();
        let text = String::from_utf8(emitted).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted,
            "VIPR checker rejected triangle weighted-packing proof:\n{text}"
        );

        // Verify a rounded edge (2*x0 + 2*x1 <= 3) is NOT used to emit an unsound rank-2 triangle
        // in CertifiedMode::Vipr, while still working in CertifiedMode::Off.
        let mut pb_rnd = builder::Builder::new();
        let rx0 = pb_rnd.add_binary().unwrap();
        let rx1 = pb_rnd.add_binary().unwrap();
        let rx2 = pb_rnd.add_binary().unwrap();
        pb_rnd
            .add_linear_domain(
                vec![(rx0, 2), (rx1, 2)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        pb_rnd
            .add_linear_domain(
                vec![(rx0, 1), (rx2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        pb_rnd
            .add_linear_domain(
                vec![(rx1, 1), (rx2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(2)),
            )
            .unwrap();
        let lvl_rnd = pb_rnd
            .add_level(
                objective::Sense::Minimize,
                [(rx0, 1), (rx1, 1), (rx2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob_rnd = pb_rnd.build().unwrap();
        let stores_rnd = structure::Structure::new();
        let col_sides_rnd = exact::read_col_bound_sides(&prob_rnd);
        let row_sides_rnd = exact::read_row_bound_sides(&prob_rnd);
        let bases_rnd =
            separate::collect_base_inequalities(&prob_rnd, &row_sides_rnd, prob_rnd.validity());
        let pt_rnd = [0.45_f64, 0.45_f64, 0.45_f64];
        let env_vipr = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_rnd, &stores_rnd),
            separate::RelaxationState::new(&col_sides_rnd, &row_sides_rnd, &pt_rnd),
            separate::SeparationScope::root(prob_rnd.validity(), lvl_rnd),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let res_vipr = clique::separate(&env_vipr, &bases_rnd);
        assert!(
            !res_vipr
                .cuts
                .iter()
                .any(|c| c.terms().len() == 3 && c.upper() == 1),
            "rounded edge must not form rank-2 triangle in VIPR mode: {:?}",
            res_vipr.cuts
        );
        let env_off = env_vipr.with_certified(policy::CertifiedMode::Off);
        let res_off = clique::separate(&env_off, &bases_rnd);
        assert!(
            res_off
                .cuts
                .iter()
                .any(|c| c.terms().len() == 3 && c.upper() == 1),
            "rounded edge should still form Pass 2 triangle in non-VIPR mode"
        );
    }
}
