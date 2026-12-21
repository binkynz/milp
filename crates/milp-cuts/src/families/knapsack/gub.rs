//! GUB-partitioned DP-exact clique-lifted 0-1 knapsack cover cuts.
//!
//! # References
//!
//! - Ellis L. Johnson, Manfred W. Padberg (1981). A note on the knapsack problem with special
//!   ordered sets. Operations Research Letters 1(1):18-22.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

mod dp;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::validity;
use milp_model::kernel::cut;
use milp_model::kernel::structure;

use self::dp::{
    GubLiftWindow, dp_scan_ops, gub_dp_insert, rebuild_dp_without_group, up_lift_group_items,
};
use crate::env as separate;
use crate::families::knapsack;

#[derive(Clone, Debug)]
struct GubGroup {
    items: Vec<(structure::BinaryLiteral, i128)>,
    clique_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GubRepMode {
    MaxLp,
    MaxActiveWeight,
}

struct GubCoverInput<'a> {
    cand_indices: &'a [usize],
    f1: &'a [(structure::BinaryLiteral, i128)],
    capacity: i128,
    rep_mode: GubRepMode,
    cover_order: knapsack::CoverOrder,
}

#[derive(Clone, Copy)]
struct GubCandidate {
    g_idx: usize,
    rep_pos: usize,
    rep_lit: structure::BinaryLiteral,
    rep_w: i128,
    group_lp: f64,
}

pub(super) fn separate_gub_knapsack(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    weights: &[(structure::BinaryLiteral, i128)],
    capacity: i128,
    work: &mut u64,
    consider: &mut impl FnMut(Option<cut::Cut>),
) {
    if capacity < 0 || env.is_cancelled() || *work >= env.control.budget {
        return;
    }
    let Some(groups) = build_gub_groups(env, knapsack_data.validity, weights) else {
        return;
    };

    let cfg = env.control.settings.knapsack;
    let fix_tol = crate::settings::ppm_to_f64(cfg.fix_tol);
    let max_f1 = cfg.max_f1.as_usize();

    let mut multi_groups: Vec<usize> = Vec::new();
    let mut single_f1_cand: Vec<(usize, (structure::BinaryLiteral, i128))> = Vec::new();
    let mut single_frac: Vec<(usize, (structure::BinaryLiteral, i128))> = Vec::new();
    for (g_idx, group) in groups.iter().enumerate() {
        if group.items.len() >= 2 {
            multi_groups.push(g_idx);
        } else if let Some(&(lit, w)) = group.items.first() {
            if separate::literal_value(lit, env.relaxation.point) > 1.0 - fix_tol {
                single_f1_cand.push((g_idx, (lit, w)));
            } else {
                single_frac.push((g_idx, (lit, w)));
            }
        }
    }

    if !single_f1_cand.is_empty() {
        for fix_order in [
            knapsack::FixOrder::AscendingWeight,
            knapsack::FixOrder::DescendingRatio,
        ] {
            let mut f1_sorted = single_f1_cand.clone();
            match fix_order {
                knapsack::FixOrder::AscendingWeight => {
                    f1_sorted.sort_by(|l, r| l.1.1.cmp(&r.1.1).then_with(|| l.1.0.cmp(&r.1.0)));
                }
                knapsack::FixOrder::DescendingRatio => f1_sorted.sort_by(|l, r| {
                    let lr = (1.0 - separate::literal_value(l.1.0, env.relaxation.point)).max(0.0)
                        / (l.1.1 as f64);
                    let rr = (1.0 - separate::literal_value(r.1.0, env.relaxation.point)).max(0.0)
                        / (r.1.1 as f64);
                    rr.total_cmp(&lr)
                        .then_with(|| l.1.1.cmp(&r.1.1))
                        .then_with(|| l.1.0.cmp(&r.1.0))
                }),
            }
            let multi_max_sum: i128 = multi_groups
                .iter()
                .filter_map(|&gi| groups.get(gi))
                .map(|g| g.items.iter().map(|&(_, w)| w).max().unwrap_or(0))
                .fold(0_i128, i128::saturating_add);
            let single_sum: i128 = single_frac
                .iter()
                .chain(f1_sorted.iter())
                .fold(0_i128, |acc, &(_, (_, w))| acc.saturating_add(w));
            let mut rem_max_sum = multi_max_sum.saturating_add(single_sum);
            let mut res_cap = capacity;
            let mut f1_items = Vec::new();
            let mut cand_group_indices: Vec<usize> = multi_groups.clone();
            for &(gi, _) in &single_frac {
                cand_group_indices.push(gi);
            }
            for (gi, (lit, w)) in f1_sorted {
                if f1_items.len() < max_f1
                    && w <= res_cap
                    && let Some(next_cap) = res_cap.checked_sub(w)
                    && rem_max_sum.saturating_sub(w) > next_cap
                {
                    f1_items.push((lit, w));
                    res_cap = next_cap;
                    rem_max_sum = rem_max_sum.saturating_sub(w);
                } else {
                    cand_group_indices.push(gi);
                }
            }
            cand_group_indices.sort_unstable();
            if !f1_items.is_empty() {
                for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
                    for cover_order in [knapsack::CoverOrder::Density, knapsack::CoverOrder::Value]
                    {
                        if env.is_cancelled() || *work >= env.control.budget {
                            return;
                        }
                        consider(lift_gub_cover(
                            env,
                            base_lookup,
                            knapsack_data,
                            &groups,
                            GubCoverInput {
                                cand_indices: &cand_group_indices,
                                f1: &f1_items,
                                capacity: res_cap,
                                rep_mode,
                                cover_order,
                            },
                            work,
                        ));
                    }
                }
            }
        }
    }

    let all_group_indices: Vec<usize> = (0..groups.len()).collect();
    for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
        for cover_order in [knapsack::CoverOrder::Density, knapsack::CoverOrder::Value] {
            if env.is_cancelled() || *work >= env.control.budget {
                return;
            }
            consider(lift_gub_cover(
                env,
                base_lookup,
                knapsack_data,
                &groups,
                GubCoverInput {
                    cand_indices: &all_group_indices,
                    f1: &[],
                    capacity,
                    rep_mode,
                    cover_order,
                },
                work,
            ));
        }
    }
}

fn build_gub_groups(
    env: &separate::SeparationEnv<'_>,
    knapsack_validity: validity::Validity,
    weights: &[(structure::BinaryLiteral, i128)],
) -> Option<Vec<GubGroup>> {
    if weights.len() < 2 || env.model.structure.cliques.records().is_empty() {
        return None;
    }
    let lit_to_idx: BTreeMap<structure::BinaryLiteral, usize> = weights
        .iter()
        .enumerate()
        .map(|(idx, &(lit, _))| (lit, idx))
        .collect();
    let mut cand_cliques: BTreeSet<usize> = BTreeSet::new();
    for &(lit, _) in weights {
        for &cid in env.model.structure.cliques.cliques_of(lit.column) {
            cand_cliques.insert(cid);
        }
    }
    if cand_cliques.is_empty() {
        return None;
    }

    let mut ranked: Vec<(usize, f64, usize, Vec<usize>)> = Vec::new();
    for cid in cand_cliques {
        let Some(rec) = env.model.structure.cliques.records().get(cid) else {
            continue;
        };
        if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if separate::join_validity(knapsack_validity, rec.validity, env.scope.lineage).is_none() {
            continue;
        }
        let mut overlap = Vec::new();
        let mut lp_sum = 0.0_f64;
        for &member in &rec.members {
            if let Some(&idx) = lit_to_idx.get(&member) {
                overlap.push(idx);
                lp_sum += separate::literal_value(member, env.relaxation.point);
            }
        }
        overlap.sort_unstable();
        overlap.dedup();
        if overlap.len() >= 2 {
            ranked.push((overlap.len(), lp_sum, cid, overlap));
        }
    }
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| r.1.total_cmp(&l.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    let mut assigned = vec![false; weights.len()];
    let mut groups: Vec<GubGroup> = Vec::new();
    for (_, _, cid, overlap) in ranked {
        let mut free_items = Vec::new();
        for idx in overlap {
            if !assigned.get(idx).copied().unwrap_or(true)
                && let Some(&pair) = weights.get(idx)
            {
                free_items.push((idx, pair));
            }
        }
        if free_items.len() >= 2 {
            for (idx, _) in &free_items {
                if let Some(slot) = assigned.get_mut(*idx) {
                    *slot = true;
                }
            }
            groups.push(GubGroup {
                items: free_items.into_iter().map(|(_, p)| p).collect(),
                clique_idx: Some(cid),
            });
        }
    }
    if groups.is_empty() {
        return None;
    }
    for (idx, &pair) in weights.iter().enumerate() {
        if !assigned.get(idx).copied().unwrap_or(true) {
            groups.push(GubGroup {
                items: vec![pair],
                clique_idx: None,
            });
        }
    }

    Some(groups)
}

fn lift_gub_cover(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    groups: &[GubGroup],
    input: GubCoverInput<'_>,
    work: &mut u64,
) -> Option<cut::Cut> {
    if input.capacity < 0
        || input.cand_indices.len() < 2
        || env.is_cancelled()
        || *work >= env.control.budget
    {
        return None;
    }
    let cfg = env.control.settings.knapsack;
    let fix_tol = crate::settings::ppm_to_f64(cfg.fix_tol);
    let max_dp_cover = cfg.max_dp_cover.as_usize();
    let max_dp_rhs = cfg.max_dp_rhs.as_usize();
    let max_f1 = cfg.max_f1.as_usize();
    if input.f1.len() > max_f1 {
        return None;
    }

    let mut cands: Vec<GubCandidate> = Vec::with_capacity(input.cand_indices.len());
    for &g_idx in input.cand_indices {
        let group = groups.get(g_idx)?;
        if group.items.is_empty() {
            continue;
        }
        let mut group_lp = 0.0_f64;
        let mut best_rep: Option<(bool, f64, i128, usize, structure::BinaryLiteral)> = None;
        for (pos, &(lit, w)) in group.items.iter().enumerate() {
            let lp = separate::literal_value(lit, env.relaxation.point);
            group_lp += lp;
            let active = lp > fix_tol;
            let better = best_rep
                .as_ref()
                .is_none_or(|&(b_act, b_lp, b_w, _, b_lit)| match input.rep_mode {
                    GubRepMode::MaxLp => {
                        lp.total_cmp(&b_lp) == Ordering::Greater
                            || (lp.total_cmp(&b_lp) == Ordering::Equal
                                && (w > b_w || (w == b_w && lit < b_lit)))
                    }
                    GubRepMode::MaxActiveWeight => {
                        (active, w).cmp(&(b_act, b_w)) == Ordering::Greater
                            || (active == b_act
                                && w == b_w
                                && (lp.total_cmp(&b_lp) == Ordering::Greater
                                    || (lp.total_cmp(&b_lp) == Ordering::Equal && lit < b_lit)))
                    }
                });
            if better {
                best_rep = Some((active, lp, w, pos, lit));
            }
        }
        let (_, _, rep_w, rep_pos, rep_lit) = best_rep?;
        cands.push(GubCandidate {
            g_idx,
            rep_pos,
            rep_lit,
            rep_w,
            group_lp,
        });
    }

    match input.cover_order {
        knapsack::CoverOrder::Density => cands.sort_by(|l, r| {
            let lr = (1.0 - l.group_lp).max(0.0) / (l.rep_w as f64);
            let rr = (1.0 - r.group_lp).max(0.0) / (r.rep_w as f64);
            lr.total_cmp(&rr).then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
        knapsack::CoverOrder::Value => cands.sort_by(|l, r| {
            r.group_lp
                .total_cmp(&l.group_lp)
                .then_with(|| r.rep_w.cmp(&l.rep_w))
                .then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
    }

    let mut taken: Vec<GubCandidate> = Vec::new();
    let mut taken_sum = 0_i128;
    for cand in cands {
        if taken_sum > input.capacity {
            break;
        }
        taken_sum = taken_sum.checked_add(cand.rep_w)?;
        taken.push(cand);
    }
    if taken_sum <= input.capacity {
        return None;
    }

    taken.sort_by(|l, r| {
        l.group_lp
            .total_cmp(&r.group_lp)
            .then_with(|| r.rep_w.cmp(&l.rep_w))
            .then_with(|| l.rep_lit.cmp(&r.rep_lit))
    });
    let mut total = taken_sum;
    let mut minimal: Vec<GubCandidate> = Vec::with_capacity(taken.len());
    for item in taken {
        let next = total.checked_sub(item.rep_w)?;
        if next > input.capacity {
            total = next;
        } else {
            minimal.push(item);
        }
    }

    if minimal.len() < 2 || minimal.len() > max_dp_cover {
        return None;
    }
    let size = i128::try_from(minimal.len()).ok()?;
    let rhs = size.checked_sub(1)?;
    let dp_len = if input.f1.is_empty() {
        minimal.len()
    } else {
        max_dp_rhs
    };
    if !input.f1.is_empty() && minimal.len() >= dp_len {
        return None;
    }
    let dp_len_i128 = i128::try_from(dp_len).ok()?;

    let mut dp: Vec<Option<i128>> = vec![None; dp_len];
    if let Some(zero) = dp.first_mut() {
        *zero = Some(0);
    }
    let mut lifted_map: BTreeMap<usize, Vec<(structure::BinaryLiteral, i128, i128)>> =
        BTreeMap::new();
    let mut cover_groups: BTreeSet<usize> = BTreeSet::new();
    for &c in &minimal {
        cover_groups.insert(c.g_idx);
        lifted_map.insert(c.g_idx, vec![(c.rep_lit, 1_i128, c.rep_w)]);
        knapsack::dp_insert(&mut dp, 1, c.rep_w);
        *work = work.saturating_add(dp_scan_ops(dp_len));
    }

    let mut window = GubLiftWindow {
        rhs,
        cap_cur: input.capacity,
        dp_len,
        dp_len_i128,
        has_f1: !input.f1.is_empty(),
    };
    let sort_items_desc = |items: &mut [(structure::BinaryLiteral, i128)]| {
        items.sort_by(|l, r| {
            separate::literal_value(r.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(l.0, env.relaxation.point))
                .then_with(|| r.1.cmp(&l.1))
                .then_with(|| l.0.cmp(&r.0))
        });
    };

    let mut cover_with_rem: Vec<(f64, GubCandidate)> = minimal
        .iter()
        .filter_map(|&c| {
            let group = groups.get(c.g_idx)?;
            if group.items.len() <= 1 {
                return None;
            }
            let max_rem_lp = group
                .items
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != c.rep_pos)
                .map(|(_, &(lit, _))| separate::literal_value(lit, env.relaxation.point))
                .fold(0.0_f64, f64::max);
            Some((max_rem_lp, c))
        })
        .collect();
    cover_with_rem.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.g_idx.cmp(&r.1.g_idx)));

    let mut deferred_group_f0: Vec<(usize, Vec<(structure::BinaryLiteral, i128)>)> = Vec::new();
    for (_, c) in cover_with_rem {
        let group = groups.get(c.g_idx)?;
        let mut rem_items: Vec<(structure::BinaryLiteral, i128)> = group
            .items
            .iter()
            .enumerate()
            .filter_map(|(pos, &pair)| (pos != c.rep_pos).then_some(pair))
            .collect();
        sort_items_desc(&mut rem_items);

        let lift_now = if window.has_f1 {
            let (active_rem, f0_rem): (Vec<_>, Vec<_>) =
                rem_items.into_iter().partition(|&(lit, _)| {
                    separate::literal_value(lit, env.relaxation.point) >= fix_tol
                });
            if !f0_rem.is_empty() {
                deferred_group_f0.push((c.g_idx, f0_rem));
            }
            active_rem
        } else {
            rem_items
        };

        if lift_now.is_empty() {
            continue;
        }
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        let mut dp_without_g = rebuild_dp_without_group(dp_len, c.g_idx, &lifted_map, &[], work);
        let mut new_entries = lifted_map.get(&c.g_idx)?.clone();
        up_lift_group_items(&dp_without_g, &window, &lift_now, &mut new_entries)?;
        gub_dp_insert(&mut dp_without_g, &new_entries, work);
        dp = dp_without_g;
        lifted_map.insert(c.g_idx, new_entries);
    }

    let mut external_groups: Vec<(f64, usize)> = input
        .cand_indices
        .iter()
        .copied()
        .filter(|g_idx| !cover_groups.contains(g_idx))
        .filter_map(|g_idx| {
            let group = groups.get(g_idx)?;
            let max_lp = group
                .items
                .iter()
                .map(|&(lit, _)| separate::literal_value(lit, env.relaxation.point))
                .fold(0.0_f64, f64::max);
            Some((max_lp, g_idx))
        })
        .collect();
    external_groups.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    let (active_external, f0_external): (Vec<_>, Vec<_>) = external_groups
        .into_iter()
        .partition(|&(max_lp, _)| max_lp >= fix_tol);

    for (_, g_idx) in active_external {
        let group = groups.get(g_idx)?;
        let mut items = group.items.clone();
        sort_items_desc(&mut items);
        let lift_now = if window.has_f1 {
            let (active_items, f0_items): (Vec<_>, Vec<_>) =
                items.into_iter().partition(|&(lit, _)| {
                    separate::literal_value(lit, env.relaxation.point) >= fix_tol
                });
            if !f0_items.is_empty() {
                deferred_group_f0.push((g_idx, f0_items));
            }
            active_items
        } else {
            items
        };
        if lift_now.is_empty() {
            continue;
        }
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        let mut new_entries: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
        if up_lift_group_items(&dp, &window, &lift_now, &mut new_entries)? {
            gub_dp_insert(&mut dp, &new_entries, work);
            lifted_map.insert(g_idx, new_entries);
        }
    }

    // Down-lift `F1` variables before `F0` up-lifting so `dp` avoids `F0` inflation.
    let mut f1_lifted: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
    for &(lit, w) in input.f1 {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        window.cap_cur = window.cap_cur.checked_add(w)?;
        if dp
            .last()
            .copied()
            .flatten()
            .is_some_and(|dw| dw <= window.cap_cur)
        {
            return None;
        }
        let m_max = (0..window.dp_len).rfind(|&k| {
            dp.get(k)
                .copied()
                .flatten()
                .is_some_and(|dw| dw <= window.cap_cur)
        })?;
        *work = work.saturating_add(dp_scan_ops(window.dp_len));
        let beta = i128::try_from(m_max)
            .ok()?
            .saturating_sub(window.rhs)
            .max(0);
        window.rhs = window.rhs.checked_add(beta)?;
        if beta > 0 {
            f1_lifted.push((lit, beta, w));
            if let Ok(step) = usize::try_from(beta) {
                knapsack::dp_insert(&mut dp, step, w);
                *work = work.saturating_add(dp_scan_ops(window.dp_len));
            }
        }
    }

    for (g_idx, f0_items) in deferred_group_f0 {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        if let Some(existing) = lifted_map.get(&g_idx).cloned() {
            let mut dp_without_g =
                rebuild_dp_without_group(window.dp_len, g_idx, &lifted_map, &f1_lifted, work);
            let mut new_entries = existing;
            if up_lift_group_items(&dp_without_g, &window, &f0_items, &mut new_entries)? {
                gub_dp_insert(&mut dp_without_g, &new_entries, work);
                dp = dp_without_g;
                lifted_map.insert(g_idx, new_entries);
            }
        } else {
            let mut new_entries = Vec::new();
            if up_lift_group_items(&dp, &window, &f0_items, &mut new_entries)? {
                gub_dp_insert(&mut dp, &new_entries, work);
                lifted_map.insert(g_idx, new_entries);
            }
        }
    }

    for (_, g_idx) in f0_external {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        let group = groups.get(g_idx)?;
        let mut items = group.items.clone();
        sort_items_desc(&mut items);
        let mut new_entries: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
        if up_lift_group_items(&dp, &window, &items, &mut new_entries)? {
            gub_dp_insert(&mut dp, &new_entries, work);
            lifted_map.insert(g_idx, new_entries);
        }
    }

    let mut row_premises = knapsack_data.row_premises.clone();
    let mut validity = knapsack_data.validity;
    let mut final_lifted: Vec<(structure::BinaryLiteral, i128)> = Vec::new();
    for (g_idx, entries) in lifted_map {
        let group = groups.get(g_idx)?;
        if entries.len() >= 2
            && let Some(cid) = group.clique_idx
            && let Some(rec) = env.model.structure.cliques.records().get(cid)
        {
            validity = separate::join_validity(validity, rec.validity, env.scope.lineage)?;
            if let Some(sr) = rec.support
                && let Some((sr_rows, sr_val)) =
                    base_lookup.row_premises_from_support(env, sr, &rec.members)
            {
                validity = separate::join_validity(validity, sr_val, env.scope.lineage)?;
                row_premises.extend(sr_rows);
            }
        }
        for (lit, alpha, _) in entries {
            final_lifted.push((lit, alpha));
        }
    }
    for (lit, beta, _) in f1_lifted {
        final_lifted.push((lit, beta));
    }

    knapsack::build_knapsack_cut(
        env,
        &row_premises,
        &knapsack_data.bound_premises,
        validity,
        final_lifted,
        window.rhs,
    )
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, problem};
    use milp_model::kernel::{cut, cut_proof as cp, model, structure};
    use milp_testkit::proptest_config;

    use super::{build_gub_groups, separate_gub_knapsack};
    use crate::env as separate;
    use crate::families::knapsack;
    use crate::{exact, settings};

    fn build_gub_problem(
        weights: &[i64],
        capacity: i64,
        cliques: &[Vec<usize>],
    ) -> (problem::Problem, constraint::Id, Vec<constraint::Id>) {
        let mut b = builder::Builder::new();
        let vars: Vec<_> = (0..weights.len())
            .map(|_| b.add_binary().expect("bin"))
            .collect();
        let k_terms: Vec<_> = vars.iter().copied().zip(weights.iter().copied()).collect();
        let k_row = b
            .add_linear_domain(
                k_terms,
                domain::Range::AtMost(capacity),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("knapsack row");
        let mut c_rows = Vec::with_capacity(cliques.len());
        for (i, group) in cliques.iter().enumerate() {
            let terms: Vec<_> = group
                .iter()
                .map(|&idx| (*vars.get(idx).expect("var"), 1_i64))
                .collect();
            let cid = b
                .add_linear_domain(
                    terms,
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(
                        u32::try_from(i + 1).expect("tag"),
                    )),
                )
                .expect("clique row");
            c_rows.push(cid);
        }
        b.objective(vars.iter().map(|&v| (v, 1)).collect())
            .expect("obj");
        (b.build().expect("prob"), k_row, c_rows)
    }

    fn prepare_env_data(
        prob: &problem::Problem,
    ) -> (
        structure::Structure,
        Vec<exact::BoundSides>,
        Vec<exact::BoundSides>,
        Vec<separate::BaseInequality>,
    ) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let km = model::Model::from_problem(prob).expect("model");
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
        (st, col_sides, row_sides, bases)
    }

    fn binary_knapsack_from_row(
        prob: &problem::Problem,
        k_row: constraint::Id,
        weights: &[i64],
        capacity: i64,
    ) -> (
        knapsack::BinaryKnapsack,
        Vec<(structure::BinaryLiteral, i128)>,
    ) {
        let w_lits: Vec<_> = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let col = problem::column::Id::new(u32::try_from(i).expect("slot"));
                (
                    structure::BinaryLiteral::new(col, structure::BinaryPolarity::One),
                    i128::from(w),
                )
            })
            .collect();
        let data = knapsack::BinaryKnapsack {
            weights: w_lits.clone(),
            capacity: i128::from(capacity),
            row_premises: vec![(
                cp::RowPremise::problem(k_row, domain::Side::Upper, 1, capacity),
                1,
            )],
            bound_premises: Vec::new(),
            validity: prob.validity(),
        };
        (data, w_lits)
    }

    fn feasible_assignments(
        weights: &[i64],
        capacity: i64,
        cliques: &[Vec<usize>],
    ) -> Vec<Vec<i128>> {
        let n = weights.len();
        let mut out = Vec::new();
        for mask in 0..(1_usize << n) {
            let x: Vec<i128> = (0..n).map(|i| i128::from(((mask >> i) & 1) != 0)).collect();
            let k_sum: i128 = x
                .iter()
                .zip(weights.iter())
                .map(|(&xi, &wi)| xi * i128::from(wi))
                .sum();
            if k_sum > i128::from(capacity) {
                continue;
            }
            let cliques_ok = cliques.iter().all(|g| {
                g.iter()
                    .map(|&idx| x.get(idx).copied().expect("x"))
                    .sum::<i128>()
                    <= 1
            });
            if cliques_ok {
                out.push(x);
            }
        }
        out
    }

    fn cut_lp_violation(c: &cut::Cut, point: &[f64]) -> f64 {
        let lhs: f64 = c
            .terms()
            .iter()
            .map(|&(col, coeff)| (coeff as f64) * point.get(col.slot()).copied().expect("point"))
            .sum();
        lhs - (c.upper() as f64)
    }

    #[test]
    fn gub_knapsack_emits_valid_violated_cut_with_f1_down_lifting_and_handles_edges() {
        // 3x0 + 4x1 + 3x2 + 4x3 + 2x4 <= 5
        // GUB cliques: x0 + x1 <= 1, x2 + x3 <= 1; singleton x4 fixed at LP = 1.0 (F1 path).
        let weights = [3_i64, 4, 3, 4, 2];
        let capacity = 5_i64;
        let cliques = vec![vec![0, 1], vec![2, 3]];
        let (prob, k_row, _c_rows) = build_gub_problem(&weights, capacity, &cliques);
        let (st, col_sides, row_sides, bases) = prepare_env_data(&prob);
        let (k_data, w_lits) = binary_knapsack_from_row(&prob, k_row, &weights, capacity);
        let point = vec![0.4, 0.5, 0.4, 0.5, 1.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            64_000,
            None,
        ));

        let run = || {
            let mut lookup = separate::SupportBaseLookup::new(prob.constraints().len(), &bases);
            let mut work = 0_u64;
            let mut emitted = Vec::new();
            separate_gub_knapsack(
                &env,
                &mut lookup,
                &k_data,
                &w_lits,
                i128::from(capacity),
                &mut work,
                &mut |cand| {
                    if let Some(c) = cand {
                        emitted.push(c);
                    }
                },
            );
            emitted
        };

        let cuts1 = run();
        let cuts2 = run();
        assert!(!cuts1.is_empty(), "expected at least one GUB knapsack cut");
        assert_eq!(cuts1, cuts2, "GUB separation must be deterministic");

        let feas = feasible_assignments(&weights, capacity, &cliques);
        assert!(!feas.is_empty());
        let mut saw_violated = false;
        for c in &cuts1 {
            for x in &feas {
                assert!(
                    c.satisfies_exact(x),
                    "GUB cut {c:?} cut off feasible assignment {x:?}"
                );
            }
            if cut_lp_violation(c, &point) > 1e-6 {
                saw_violated = true;
            }
        }
        assert!(saw_violated, "expected a GUB cut violated by LP point");

        // Edge: negative capacity emits nothing.
        let mut neg_cuts = Vec::new();
        let mut lookup = separate::SupportBaseLookup::new(prob.constraints().len(), &bases);
        let mut work = 0_u64;
        separate_gub_knapsack(
            &env,
            &mut lookup,
            &k_data,
            &w_lits,
            -1,
            &mut work,
            &mut |cand| {
                if let Some(c) = cand {
                    neg_cuts.push(c);
                }
            },
        );
        assert!(neg_cuts.is_empty());

        // Edge: zero budget emits nothing.
        let zero_env = env.with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            0,
            None,
        ));
        let mut zero_cuts = Vec::new();
        let mut lookup0 = separate::SupportBaseLookup::new(prob.constraints().len(), &bases);
        let mut work0 = 0_u64;
        separate_gub_knapsack(
            &zero_env,
            &mut lookup0,
            &k_data,
            &w_lits,
            i128::from(capacity),
            &mut work0,
            &mut |cand| {
                if let Some(c) = cand {
                    zero_cuts.push(c);
                }
            },
        );
        assert!(zero_cuts.is_empty());

        // Edge: problem with no cliques returns None from build_gub_groups.
        let (no_clq_prob, no_clq_row, _) = build_gub_problem(&weights, capacity, &[]);
        let (no_clq_st, no_clq_cs, no_clq_rs, _) = prepare_env_data(&no_clq_prob);
        let (no_clq_data, no_clq_wlits) =
            binary_knapsack_from_row(&no_clq_prob, no_clq_row, &weights, capacity);
        let no_clq_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&no_clq_prob, &no_clq_st),
            separate::RelaxationState::new(&no_clq_cs, &no_clq_rs, &point),
            separate::SeparationScope::root(no_clq_prob.validity(), objective::LevelId::new(0)),
        );
        assert!(build_gub_groups(&no_clq_env, no_clq_data.validity, &no_clq_wlits).is_none());
    }

    proptest! {
        #![proptest_config(proptest_config(32))]

        #[test]
        fn gub_knapsack_cuts_are_valid_against_brute_force_and_deterministic(
            w0 in 2_i64..=9,
            w1 in 2_i64..=9,
            w2 in 2_i64..=9,
            w3 in 2_i64..=9,
            w4 in 1_i64..=7,
            w5 in 1_i64..=7,
            capacity in 3_i64..=14,
            pts in prop::array::uniform6(0_u8..=10),
        ) {
            let weights = [w0, w1, w2, w3, w4, w5];
            let cliques = vec![vec![0, 1], vec![2, 3]];
            let (prob, k_row, _) = build_gub_problem(&weights, capacity, &cliques);
            let (st, col_sides, row_sides, bases) = prepare_env_data(&prob);
            let (k_data, w_lits) = binary_knapsack_from_row(&prob, k_row, &weights, capacity);
            let point: Vec<f64> = pts.iter().map(|&p| f64::from(p) / 10.0).collect();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                64_000,
                None,
            ));

            let run = || {
                let mut lookup = separate::SupportBaseLookup::new(prob.constraints().len(), &bases);
                let mut work = 0_u64;
                let mut out = Vec::new();
                separate_gub_knapsack(
                    &env,
                    &mut lookup,
                    &k_data,
                    &w_lits,
                    i128::from(capacity),
                    &mut work,
                    &mut |cand| {
                        if let Some(c) = cand {
                            out.push(c);
                        }
                    },
                );
                out
            };
            let cuts1 = run();
            let cuts2 = run();
            prop_assert_eq!(&cuts1, &cuts2);

            let feas = feasible_assignments(&weights, capacity, &cliques);
            for c in &cuts1 {
                for x in &feas {
                    prop_assert!(
                        c.satisfies_exact(x),
                        "GUB cut {:?} cut off feasible assignment {:?}",
                        c,
                        x
                    );
                }
            }
        }
    }
}
