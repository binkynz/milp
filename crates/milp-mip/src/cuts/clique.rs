//! Violated binary clique and conflict-extended clique inequalities.
//!
//! # References
//!
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical
//!   Programming 5(1):199-215.
//! - Karla L. Hoffman, Manfred W. Padberg (1993). Solving airline crew scheduling problems by
//!   branch-and-cut. Management Science 39(6):657-682.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;

use crate::cuts::{cut, exact, separate};
use crate::kernel::structure;

const MIN_VIOL: f64 = 1e-4;

/// Separates violated binary clique cuts over [`structure::CliqueTable`] and explicit 2-literal
/// binary conflict pairs extracted from `bases`.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let mut work = 0_u64;
    let mut cuts = Vec::new();
    let min_eff = env.control.settings.structural.min_efficacy.approximate();
    let min_viol = env
        .control
        .settings
        .structural
        .min_violation
        .approximate()
        .max(MIN_VIOL);
    let lookup = separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases);

    // 1. Check already-registered binary cliques in `Structure`.
    for rec in env.model.structure.cliques.records() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(u64::try_from(rec.members.len()).unwrap_or(1));
        if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let Some(support_id) = rec.support else {
            continue;
        };
        let Some((support_rows, row_val)) =
            lookup.row_premises_from_support(env, support_id, &rec.members)
        else {
            continue;
        };
        let Some(val1) =
            separate::join_validity(rec.validity, env.scope.validity, env.scope.lineage)
        else {
            continue;
        };
        let Some(validity) = separate::join_validity(val1, row_val, env.scope.lineage) else {
            continue;
        };

        let mut active_sum = 0.0_f64;
        for &lit in &rec.members {
            active_sum += separate::literal_value(lit, env.relaxation.point);
        }
        if active_sum <= 1.0 + min_viol {
            continue;
        }

        if let Some(c) = build_clique_cut(env, &rec.members, support_rows, validity, min_eff) {
            cuts.push(c);
        }
    }

    // 2. Discover Chvátal-rounded cliques over pairwise binary conflicts in `bases` (`sum_i x_i + sum_j x_k`).
    if work < env.control.budget && !env.is_cancelled() {
        separate_pairwise_cliques(env, bases, min_viol, min_eff, &mut work, &mut cuts);
    }

    separate::SeparationResult::completed(cuts, work)
}

#[derive(Clone)]
struct PairConflict {
    row_premises: Vec<(cut::RowPremise, i128)>,
    validity: validity::Validity,
}

fn separate_pairwise_cliques(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    min_viol: f64,
    min_eff: f64,
    work: &mut u64,
    cuts: &mut Vec<cut::Cut>,
) {
    let mut adj: BTreeMap<
        structure::BinaryLiteral,
        BTreeMap<structure::BinaryLiteral, PairConflict>,
    > = BTreeMap::new();

    for base in bases {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        if base.derivation.len() != 2 {
            continue;
        }
        if !structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let mut terms = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (terms.next(), terms.next(), terms.next())
        else {
            continue;
        };
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0)
            || !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1)
        {
            continue;
        }
        *work = work.saturating_add(2);

        if let Some((l0, l1)) =
            extract_binary_conflict_pair((c0, a0), (c1, a1), base.derivation.upper())
        {
            let entry = PairConflict {
                row_premises: base.rows.clone(),
                validity: base.validity,
            };
            adj.entry(l0).or_default().insert(l1, entry.clone());
            adj.entry(l1).or_default().insert(l0, entry);
        }
    }

    // Add direct 2-literal combinations from clique records with valid support.
    if adj.is_empty() {
        return;
    }

    let mut seeds: Vec<(f64, structure::BinaryLiteral)> = adj
        .keys()
        .copied()
        .map(|lit| (separate::literal_value(lit, env.relaxation.point), lit))
        .filter(|&(val, _)| val > 1e-4)
        .collect();
    seeds.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    let mut emitted_sets: BTreeSet<Vec<structure::BinaryLiteral>> = BTreeSet::new();

    for (_, seed) in seeds.into_iter().take(32) {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(neighbors) = adj.get(&seed) else {
            continue;
        };
        let mut cand_nbs: Vec<(f64, structure::BinaryLiteral)> = neighbors
            .keys()
            .copied()
            .filter(|&n| n != seed)
            .map(|n| (separate::literal_value(n, env.relaxation.point), n))
            .filter(|&(val, _)| val > 1e-4)
            .collect();
        cand_nbs.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

        let mut clique = vec![seed];
        for (_, next) in cand_nbs {
            if clique.iter().all(|m| {
                m.column != next.column && adj.get(m).is_some_and(|map| map.contains_key(&next))
            }) {
                clique.push(next);
            }
        }
        if clique.len() < 3 {
            continue;
        }
        let sum_lp: f64 = clique
            .iter()
            .map(|&lit| separate::literal_value(lit, env.relaxation.point))
            .sum();
        if sum_lp <= 1.0 + min_viol {
            continue;
        }
        let mut canonical = clique.clone();
        canonical.sort();
        if !emitted_sets.insert(canonical) {
            continue;
        }

        // Exact rank-1 odd-clique / pairwise Chvátal combination:
        // summing all `k*(k-1)/2` pairs `(x_i + x_j <= 1)` gives `(k - 1) * sum x_i <= k*(k-1)/2`;
        // dividing by `(k - 1)` when `k` is odd (exact Chvátal divisor `k - 1` or `2`):
        // for any odd k >= 3, `sum_{i<j} (x_i + x_j <= 1)` divided by `k - 1` gives `sum x_i <= floor(k/2)`.
        // Better yet, for k == 3 triangle: (x1+x2<=1) + (x2+x3<=1) + (x1+x3<=1) -> 2(x1+x2+x3)<=3 -> div 2 => x1+x2+x3<=1!
        let tri = &clique;
        if let Some(triangle_cut) = build_odd_triangle_clique_cut(env, tri, &adj, min_eff) {
            cuts.push(triangle_cut);
        }
    }
}

fn build_odd_triangle_clique_cut(
    env: &separate::SeparationEnv<'_>,
    lits: &[structure::BinaryLiteral],
    adj: &BTreeMap<structure::BinaryLiteral, BTreeMap<structure::BinaryLiteral, PairConflict>>,
    min_eff: f64,
) -> Option<cut::Cut> {
    if lits.len() < 3 {
        return None;
    }
    let a = *lits.first()?;
    let b = *lits.get(1)?;
    let c = *lits.get(2)?;
    let e_ab = adj.get(&a)?.get(&b)?;
    let e_ac = adj.get(&a)?.get(&c)?;
    let e_bc = adj.get(&b)?.get(&c)?;

    let v01 = separate::join_validity(env.scope.validity, e_ab.validity, env.scope.lineage)?;
    let v02 = separate::join_validity(v01, e_ac.validity, env.scope.lineage)?;
    let validity = separate::join_validity(v02, e_bc.validity, env.scope.lineage)?;

    let mut row_premises = Vec::new();
    row_premises.extend(e_ab.row_premises.iter().copied());
    row_premises.extend(e_ac.row_premises.iter().copied());
    row_premises.extend(e_bc.row_premises.iter().copied());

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
        separate::push_local_binary_premises(env.model.problem, col, is_neg, 2, &mut col_premises);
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
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Clique, env, &[], proof)?;
    let eff = cut.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn build_clique_cut(
    env: &separate::SeparationEnv<'_>,
    members: &[structure::BinaryLiteral],
    support_rows: Vec<(cut::RowPremise, i128)>,
    validity: validity::Validity,
    min_eff: f64,
) -> Option<cut::Cut> {
    if members.len() < 2 {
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
        separate::push_local_binary_premises(env.model.problem, col, is_neg, 1, &mut col_premises);
    }

    let deriv = exact::Derivation::new(raw_terms, upper)?;
    let proof = cut::CutProof::combined(
        validity,
        cut::CombinedProof::new(support_rows, col_premises, 1, cut::RoundMode::Exact),
    );
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Clique, env, &[], proof)?;
    let eff = cut.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn extract_binary_conflict_pair(
    (c0, a0): (column::Id, i128),
    (c1, a1): (column::Id, i128),
    rhs: i128,
) -> Option<(structure::BinaryLiteral, structure::BinaryLiteral)> {
    // Recognize exact x0' + x1' <= 1 under unit polarity normalization.
    let mut neg_cnt = 0_i128;
    let l0 = if a0 == 1 {
        structure::BinaryLiteral::new(c0, structure::BinaryPolarity::One)
    } else if a0 == -1 {
        neg_cnt = neg_cnt.saturating_add(1);
        structure::BinaryLiteral::new(c0, structure::BinaryPolarity::Zero)
    } else {
        return None;
    };
    let l1 = if a1 == 1 {
        structure::BinaryLiteral::new(c1, structure::BinaryPolarity::One)
    } else if a1 == -1 {
        neg_cnt = neg_cnt.saturating_add(1);
        structure::BinaryLiteral::new(c1, structure::BinaryPolarity::Zero)
    } else {
        return None;
    };

    (rhs == 1 - neg_cnt).then_some((l0, l1))
}
