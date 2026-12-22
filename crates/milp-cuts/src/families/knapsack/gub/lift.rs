//! Cover selection and DP-exact lifting for GUB-partitioned knapsack cover cuts.

use milp_model::kernel::{cut, structure};

use super::dp;
use crate::env as separate;
use crate::families::knapsack;

#[derive(Default)]
pub(super) struct GubLiftScratch {
    dp: dp::DpScratch,
    cands: Vec<super::GubCandidate>,
    taken: Vec<super::GubCandidate>,
    minimal: Vec<super::GubCandidate>,
    cover_with_rem: Vec<(f64, super::GubCandidate)>,
    external_groups: Vec<(f64, usize)>,
    f1_lifted: Vec<(structure::BinaryLiteral, i128, i128)>,
    item_lp_buf: Vec<(f64, structure::BinaryLiteral, i128)>,
    active_buf: Vec<(structure::BinaryLiteral, i128)>,
    entries_buf: Vec<(structure::BinaryLiteral, i128, i128)>,
    lifted_by_group: Vec<Vec<(structure::BinaryLiteral, i128, i128)>>,
    in_cover: Vec<bool>,
}

pub(super) fn lift_gub_cover(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    groups: &[super::GubGroup],
    input: super::GubCoverInput<'_>,
    scratch: &mut GubLiftScratch,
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

    super::select_minimal_cover(
        env.relaxation.point,
        groups,
        &input,
        fix_tol,
        &mut scratch.cands,
        &mut scratch.taken,
        &mut scratch.minimal,
    )?;
    let minimal = &scratch.minimal;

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

    scratch.dp.reset_main(dp_len);
    let lifted_by_group = &mut scratch.lifted_by_group;
    for slot in lifted_by_group.iter_mut() {
        slot.clear();
    }
    if lifted_by_group.len() < groups.len() {
        lifted_by_group.resize_with(groups.len(), Vec::new);
    }
    let in_cover = &mut scratch.in_cover;
    in_cover.clear();
    in_cover.resize(groups.len(), false);
    for &c in minimal.iter() {
        if let Some(flag) = in_cover.get_mut(c.g_idx) {
            *flag = true;
        }
        if let Some(entries) = lifted_by_group.get_mut(c.g_idx) {
            entries.push((c.rep_lit, 1_i128, c.rep_w));
        }
        knapsack::lift::dp_insert(&mut scratch.dp.dp, 1, c.rep_w);
        *work = work.saturating_add(dp::dp_scan_ops(dp_len));
    }

    let mut window = dp::GubLiftWindow {
        rhs,
        cap_cur: input.capacity,
        dp_len,
        dp_len_i128,
        has_f1: !input.f1.is_empty(),
    };

    let cover_with_rem = &mut scratch.cover_with_rem;
    cover_with_rem.clear();
    for &c in minimal.iter() {
        let group = groups.get(c.g_idx)?;
        if group.items.len() <= 1 {
            continue;
        }
        let max_rem_lp = group
            .items
            .iter()
            .enumerate()
            .filter(|&(pos, _)| pos != c.rep_pos)
            .map(|(_, &(lit, _))| separate::literal_value(lit, env.relaxation.point))
            .fold(0.0_f64, f64::max);
        cover_with_rem.push((max_rem_lp, c));
    }
    cover_with_rem.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.g_idx.cmp(&r.1.g_idx)));

    let mut f0_deferred: Vec<(usize, Vec<(structure::BinaryLiteral, i128)>)> = Vec::new();
    let mut f0_scratch: Vec<(structure::BinaryLiteral, i128)> = Vec::new();
    for &(_, c) in cover_with_rem.iter() {
        let group = groups.get(c.g_idx)?;
        super::fill_sorted_items_desc(
            &group.items,
            env.relaxation.point,
            &mut scratch.item_lp_buf,
            Some(c.rep_pos),
        );
        super::split_active_and_f0(
            &scratch.item_lp_buf,
            window.has_f1,
            fix_tol,
            &mut scratch.active_buf,
            &mut f0_scratch,
        );
        if !f0_scratch.is_empty() {
            f0_deferred.push((c.g_idx, std::mem::take(&mut f0_scratch)));
        }
        if scratch.active_buf.is_empty() {
            continue;
        }
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        let mut new_entries = std::mem::take(lifted_by_group.get_mut(c.g_idx)?);
        if new_entries.is_empty() {
            return None;
        }
        dp::rebuild_dp_without_group_into(
            dp_len,
            c.g_idx,
            lifted_by_group,
            &[],
            &mut scratch.dp.alt,
            &mut scratch.dp.next,
            work,
        );
        dp::up_lift_group_items(
            &scratch.dp.alt,
            &window,
            &scratch.active_buf,
            &mut new_entries,
        )?;
        dp::gub_dp_insert_with_scratch(
            &mut scratch.dp.alt,
            &new_entries,
            &mut scratch.dp.next,
            work,
        );
        std::mem::swap(&mut scratch.dp.dp, &mut scratch.dp.alt);
        if let Some(slot) = lifted_by_group.get_mut(c.g_idx) {
            *slot = new_entries;
        }
    }

    let external_groups = &mut scratch.external_groups;
    external_groups.clear();
    for &g_idx in input.cand_indices {
        if in_cover.get(g_idx).copied().unwrap_or(false) {
            continue;
        }
        let group = groups.get(g_idx)?;
        let max_lp = group
            .items
            .iter()
            .map(|&(lit, _)| separate::literal_value(lit, env.relaxation.point))
            .fold(0.0_f64, f64::max);
        external_groups.push((max_lp, g_idx));
    }
    external_groups.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    let mut f0_external: Vec<usize> = Vec::new();
    for &(max_lp, g_idx) in external_groups.iter() {
        if max_lp < fix_tol {
            f0_external.push(g_idx);
            continue;
        }
        let group = groups.get(g_idx)?;
        super::fill_sorted_items_desc(
            &group.items,
            env.relaxation.point,
            &mut scratch.item_lp_buf,
            None,
        );
        super::split_active_and_f0(
            &scratch.item_lp_buf,
            window.has_f1,
            fix_tol,
            &mut scratch.active_buf,
            &mut f0_scratch,
        );
        if !f0_scratch.is_empty() {
            f0_deferred.push((g_idx, std::mem::take(&mut f0_scratch)));
        }
        if scratch.active_buf.is_empty() {
            continue;
        }
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        scratch.entries_buf.clear();
        if dp::up_lift_group_items(
            &scratch.dp.dp,
            &window,
            &scratch.active_buf,
            &mut scratch.entries_buf,
        )? {
            dp::gub_dp_insert_with_scratch(
                &mut scratch.dp.dp,
                &scratch.entries_buf,
                &mut scratch.dp.next,
                work,
            );
            if let Some(slot) = lifted_by_group.get_mut(g_idx) {
                std::mem::swap(slot, &mut scratch.entries_buf);
            }
        }
    }

    // Down-lift `F1` variables before `F0` up-lifting so `dp` avoids `F0` inflation.
    let f1_lifted = &mut scratch.f1_lifted;
    f1_lifted.clear();
    for &(lit, w) in input.f1 {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        window.cap_cur = window.cap_cur.checked_add(w)?;
        if scratch
            .dp
            .dp
            .last()
            .copied()
            .flatten()
            .is_some_and(|dw| dw <= window.cap_cur)
        {
            return None;
        }
        let m_max = scratch
            .dp
            .dp
            .iter()
            .rposition(|opt| opt.is_some_and(|dw| dw <= window.cap_cur))?;
        *work = work.saturating_add(dp::dp_scan_ops(window.dp_len));
        let beta = i128::try_from(m_max)
            .ok()?
            .saturating_sub(window.rhs)
            .max(0);
        window.rhs = window.rhs.checked_add(beta)?;
        if beta > 0 {
            f1_lifted.push((lit, beta, w));
            if let Ok(step) = usize::try_from(beta) {
                knapsack::lift::dp_insert(&mut scratch.dp.dp, step, w);
                *work = work.saturating_add(dp::dp_scan_ops(window.dp_len));
            }
        }
    }

    for (g_idx, f0_items) in f0_deferred {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        if lifted_by_group
            .get(g_idx)
            .is_some_and(|existing| !existing.is_empty())
        {
            dp::rebuild_dp_without_group_into(
                window.dp_len,
                g_idx,
                lifted_by_group,
                f1_lifted,
                &mut scratch.dp.alt,
                &mut scratch.dp.next,
                work,
            );
            scratch.entries_buf.clear();
            if let Some(existing) = lifted_by_group.get(g_idx) {
                scratch.entries_buf.extend_from_slice(existing);
            }
            if dp::up_lift_group_items(
                &scratch.dp.alt,
                &window,
                &f0_items,
                &mut scratch.entries_buf,
            )? {
                dp::gub_dp_insert_with_scratch(
                    &mut scratch.dp.alt,
                    &scratch.entries_buf,
                    &mut scratch.dp.next,
                    work,
                );
                std::mem::swap(&mut scratch.dp.dp, &mut scratch.dp.alt);
                if let Some(slot) = lifted_by_group.get_mut(g_idx) {
                    std::mem::swap(slot, &mut scratch.entries_buf);
                }
            }
        } else {
            scratch.entries_buf.clear();
            if dp::up_lift_group_items(
                &scratch.dp.dp,
                &window,
                &f0_items,
                &mut scratch.entries_buf,
            )? {
                dp::gub_dp_insert_with_scratch(
                    &mut scratch.dp.dp,
                    &scratch.entries_buf,
                    &mut scratch.dp.next,
                    work,
                );
                if let Some(slot) = lifted_by_group.get_mut(g_idx) {
                    std::mem::swap(slot, &mut scratch.entries_buf);
                }
            }
        }
    }

    for g_idx in f0_external {
        if env.is_cancelled() || *work >= env.control.budget {
            return None;
        }
        let group = groups.get(g_idx)?;
        super::fill_sorted_items_desc(
            &group.items,
            env.relaxation.point,
            &mut scratch.item_lp_buf,
            None,
        );
        scratch.active_buf.clear();
        scratch.active_buf.reserve(scratch.item_lp_buf.len());
        for &(_, lit, w) in &scratch.item_lp_buf {
            scratch.active_buf.push((lit, w));
        }
        scratch.entries_buf.clear();
        if dp::up_lift_group_items(
            &scratch.dp.dp,
            &window,
            &scratch.active_buf,
            &mut scratch.entries_buf,
        )? {
            dp::gub_dp_insert_with_scratch(
                &mut scratch.dp.dp,
                &scratch.entries_buf,
                &mut scratch.dp.next,
                work,
            );
            if let Some(slot) = lifted_by_group.get_mut(g_idx) {
                std::mem::swap(slot, &mut scratch.entries_buf);
            }
        }
    }

    let mut row_premises = knapsack_data.row_premises.clone();
    let mut validity = knapsack_data.validity;
    let mut final_lifted: Vec<(structure::BinaryLiteral, i128)> = Vec::new();
    for (g_idx, entries) in lifted_by_group.iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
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
        for &(lit, alpha, _) in entries {
            final_lifted.push((lit, alpha));
        }
    }
    for &(lit, beta, _) in f1_lifted.iter() {
        final_lifted.push((lit, beta));
    }

    knapsack::lift::build_knapsack_cut(
        env,
        &row_premises,
        &knapsack_data.bound_premises,
        validity,
        final_lifted,
        window.rhs,
    )
}
