//! GUB-partitioned DP-exact clique-lifted 0-1 knapsack cover cuts.
//!
//! # References
//!
//! - Ellis L. Johnson, Manfred W. Padberg (1981). A note on the knapsack problem with special
//!   ordered sets. Operations Research Letters 1(1):18-22.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::validity;
use milp_model::kernel::cut;
use milp_model::kernel::structure;

use crate::cuts::{knapsack, separate};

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
    consider: &mut impl FnMut(Option<cut::Cut>),
) {
    if capacity < 0 {
        return;
    }
    let Some(groups) = build_gub_groups(env, knapsack_data.validity, weights) else {
        return;
    };

    let cfg = env.control.settings.knapsack;
    let fix_tol = cfg.fix_tol.approximate();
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
                        ));
                    }
                }
            }
        }
    }

    let all_group_indices: Vec<usize> = (0..groups.len()).collect();
    for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
        for cover_order in [knapsack::CoverOrder::Density, knapsack::CoverOrder::Value] {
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

struct GubLiftWindow {
    rhs: i128,
    cap_cur: i128,
    dp_len: usize,
    dp_len_i128: i128,
    has_f1: bool,
}

fn up_lift_group_items(
    dp: &[Option<i128>],
    window: &GubLiftWindow,
    items: &[(structure::BinaryLiteral, i128)],
    out: &mut Vec<(structure::BinaryLiteral, i128, i128)>,
) -> Option<bool> {
    let mut added = false;
    for &(lit, w) in items {
        let alpha = knapsack::dp_up_lift(dp, window.rhs, window.cap_cur, w)?;
        if window.has_f1 && alpha >= window.dp_len_i128 {
            return None;
        }
        if alpha > 0 {
            out.push((lit, alpha, w));
            added = true;
        }
    }

    Some(added)
}

fn rebuild_dp_without_group(
    dp_len: usize,
    exclude_g_idx: usize,
    lifted_map: &BTreeMap<usize, Vec<(structure::BinaryLiteral, i128, i128)>>,
    f1_lifted: &[(structure::BinaryLiteral, i128, i128)],
) -> Vec<Option<i128>> {
    let mut dp_without_g: Vec<Option<i128>> = vec![None; dp_len];
    if let Some(zero) = dp_without_g.first_mut() {
        *zero = Some(0);
    }
    for (&h_idx, entries) in lifted_map {
        if h_idx != exclude_g_idx {
            gub_dp_insert(&mut dp_without_g, entries);
        }
    }
    for &(_, beta, weight) in f1_lifted {
        if let Ok(step) = usize::try_from(beta) {
            knapsack::dp_insert(&mut dp_without_g, step, weight);
        }
    }

    dp_without_g
}

fn lift_gub_cover(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    groups: &[GubGroup],
    input: GubCoverInput<'_>,
) -> Option<cut::Cut> {
    if input.capacity < 0 || input.cand_indices.len() < 2 {
        return None;
    }
    let cfg = env.control.settings.knapsack;
    let fix_tol = cfg.fix_tol.approximate();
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
        let mut dp_without_g = rebuild_dp_without_group(dp_len, c.g_idx, &lifted_map, &[]);
        let mut new_entries = lifted_map.get(&c.g_idx)?.clone();
        up_lift_group_items(&dp_without_g, &window, &lift_now, &mut new_entries)?;
        gub_dp_insert(&mut dp_without_g, &new_entries);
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
        let mut new_entries: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
        if up_lift_group_items(&dp, &window, &lift_now, &mut new_entries)? {
            gub_dp_insert(&mut dp, &new_entries);
            lifted_map.insert(g_idx, new_entries);
        }
    }

    // Down-lift `F1` variables before `F0` up-lifting so `dp` avoids `F0` inflation.
    let mut f1_lifted: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
    for &(lit, w) in input.f1 {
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
        let beta = i128::try_from(m_max)
            .ok()?
            .saturating_sub(window.rhs)
            .max(0);
        window.rhs = window.rhs.checked_add(beta)?;
        if beta > 0 {
            f1_lifted.push((lit, beta, w));
            if let Ok(step) = usize::try_from(beta) {
                knapsack::dp_insert(&mut dp, step, w);
            }
        }
    }

    for (g_idx, f0_items) in deferred_group_f0 {
        if let Some(existing) = lifted_map.get(&g_idx).cloned() {
            let mut dp_without_g =
                rebuild_dp_without_group(window.dp_len, g_idx, &lifted_map, &f1_lifted);
            let mut new_entries = existing;
            if up_lift_group_items(&dp_without_g, &window, &f0_items, &mut new_entries)? {
                gub_dp_insert(&mut dp_without_g, &new_entries);
                dp = dp_without_g;
                lifted_map.insert(g_idx, new_entries);
            }
        } else {
            let mut new_entries = Vec::new();
            if up_lift_group_items(&dp, &window, &f0_items, &mut new_entries)? {
                gub_dp_insert(&mut dp, &new_entries);
                lifted_map.insert(g_idx, new_entries);
            }
        }
    }

    for (_, g_idx) in f0_external {
        let group = groups.get(g_idx)?;
        let mut items = group.items.clone();
        sort_items_desc(&mut items);
        let mut new_entries: Vec<(structure::BinaryLiteral, i128, i128)> = Vec::new();
        if up_lift_group_items(&dp, &window, &items, &mut new_entries)? {
            gub_dp_insert(&mut dp, &new_entries);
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

fn gub_dp_insert(
    dp: &mut [Option<i128>],
    group_entries: &[(structure::BinaryLiteral, i128, i128)],
) {
    let mut next = dp.to_vec();
    let mut changed = false;
    for &(_, alpha, weight) in group_entries {
        let Ok(step) = usize::try_from(alpha) else {
            continue;
        };
        if step == 0 || step >= dp.len() {
            continue;
        }
        for k in step..dp.len() {
            if let Some(prev) = dp.get(k - step).copied().flatten()
                && let Some(cand_w) = prev.checked_add(weight)
                && let Some(slot) = next.get_mut(k)
                && slot.is_none_or(|old| cand_w < old)
            {
                *slot = Some(cand_w);
                changed = true;
            }
        }
    }
    if changed {
        dp.copy_from_slice(&next);
    }
}
