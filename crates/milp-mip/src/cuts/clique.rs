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

        // 2. Extract packing cliques (`len >= 2`) from unit-coefficient binary bases before
        //    implication ingestion so base packing structure is never starved.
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
            *work = work.saturating_add(1);
            if let Some(indexed) = extract_binary_packing(env, base) {
                out.add_clique(indexed.members, indexed.rows, indexed.validity, work);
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
            .map_or(&[], |c| c.rows.as_slice())
    }

    fn add_clique(
        &mut self,
        mut members: Vec<structure::BinaryLiteral>,
        rows: Vec<(cut::RowPremise, i128)>,
        scope: validity::Validity,
        work: &mut u64,
    ) {
        members.sort();
        members.dedup();
        if members.len() < 2 {
            return;
        }
        let Ok(clique_idx) = u32::try_from(self.cliques.len()) else {
            return;
        };
        *work = work.saturating_add(u64::try_from(members.len().div_ceil(8).max(1)).unwrap_or(1));
        for &lit in &members {
            self.lit_to_cliques.entry(lit).or_default().push(clique_idx);
        }
        self.cliques.push(IndexedClique {
            members,
            rows,
            validity: scope,
        });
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
                        if !clique.rows.is_empty() {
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
            let sorted = entry.members.clone();
            if seen_cuts.insert((sorted.clone(), 1))
                && let Some(cut_obj) = build_clique_cut(
                    env,
                    &sorted,
                    &entry.rows,
                    scope,
                    min_eff,
                    cut::RoundMode::IntegerRounded,
                )
            {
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
                        &common_rows,
                        scope,
                        min_eff,
                        cut::RoundMode::IntegerRounded,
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
                        &[],
                        scope,
                        min_eff,
                        cut::RoundMode::IntegerRounded,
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

fn build_clique_cut(
    env: &separate::SeparationEnv<'_>,
    members: &[structure::BinaryLiteral],
    support_rows: &[(cut::RowPremise, i128)],
    validity: validity::Validity,
    min_eff: f64,
    round_mode: cut::RoundMode,
) -> Option<cut::Cut> {
    if members.len() < 2 || (env.is_certified_vipr() && support_rows.is_empty()) {
        return None;
    }
    let mut raw_terms = Vec::with_capacity(members.len());
    let mut col_premises = Vec::new();
    let mut upper = 1_i128;

    for &lit in members {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, lit.column) {
            return None;
        }
        let ((col, coeff), cnst) = separate::literal_restore(lit, 1)?;
        raw_terms.push((col, coeff));
        upper = upper.checked_sub(cnst)?;
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg {
            col_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, 1), 1));
        }
        separate::push_local_binary_premises(env.model.problem, col, true, 1, &mut col_premises);
    }

    let deriv = exact::Derivation::new(raw_terms, upper)?;
    let proof = cut::CutProof::combined(
        validity,
        cut::CombinedProof::new(support_rows.to_vec(), col_premises, 1, round_mode),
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
) -> Option<IndexedClique> {
    if base.derivation.len() < 2 {
        return None;
    }
    let mut lits = Vec::with_capacity(base.derivation.len());
    let mut rhs = base.derivation.upper();
    let mut scope = base.validity;
    for (col, coeff) in base.derivation.terms() {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            return None;
        }
        if !separate::is_global_binary_column(env.model.problem, col) {
            scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
        }
        if coeff == 1 {
            lits.push(structure::BinaryLiteral::new(
                col,
                structure::BinaryPolarity::One,
            ));
        } else if coeff == -1 {
            rhs = rhs.checked_add(1)?;
            lits.push(structure::BinaryLiteral::new(
                col,
                structure::BinaryPolarity::Zero,
            ));
        } else {
            return None;
        }
    }
    if rhs != 1 {
        return None;
    }

    Some(IndexedClique {
        members: lits,
        rows: base.rows.clone(),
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
}
