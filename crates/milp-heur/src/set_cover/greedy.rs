//! Priority-ordered greedy cover construction and scoring for set-covering heuristics.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use milp_core::clock;

use super::cover_model;

#[derive(Clone, Copy)]
pub(super) struct GreedyCandidate {
    pub(super) unblocked: bool,
    pub(super) score: f64,
    pub(super) gain: i64,
    pub(super) orig_cost: f64,
    pub(super) col_idx: usize,
    pub(super) orig_slot: usize,
    pub(super) ver: u32,
}

impl GreedyCandidate {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.unblocked
            .cmp(&other.unblocked)
            .then_with(|| other.score.total_cmp(&self.score))
            .then_with(|| self.gain.cmp(&other.gain))
            .then_with(|| other.orig_cost.total_cmp(&self.orig_cost))
            .then_with(|| other.orig_slot.cmp(&self.orig_slot))
            .then_with(|| other.col_idx.cmp(&self.col_idx))
            .then_with(|| self.ver.cmp(&other.ver))
    }
}

impl PartialEq for GreedyCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_key(other) == Ordering::Equal
    }
}

impl Eq for GreedyCandidate {}

impl PartialOrd for GreedyCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GreedyCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_key(other)
    }
}

pub(super) fn greedy_score(rc: f64, weighted_gain: f64) -> f64 {
    let g = weighted_gain.max(1.0);
    if !rc.is_finite() {
        0.0
    } else if rc >= 0.0 {
        rc / g
    } else {
        rc * g
    }
}

#[derive(Clone)]
pub(super) struct CoverSolution {
    pub(super) selected: Vec<bool>,
    pub(super) cover_violations: usize,
    pub(super) pack_violations: usize,
    pub(super) orig_obj: f64,
}

pub(super) fn breaks_blocked_complement(
    model: &cover_model::CoverModel,
    col: usize,
    cov_sum: &[i128],
    unblocked_coverers: &[usize],
) -> bool {
    model.col_cover_rows.get(col).is_some_and(|adj| {
        adj.iter().any(|&occ| {
            if occ.sense_one {
                return false;
            }
            let r_rhs = i128::from(model.cover_rows.get(occ.row).map_or(0, |r| r.rhs));
            let cur_cs = cov_sum.get(occ.row).copied().unwrap_or(0);
            let next_cs = cur_cs.saturating_sub(i128::from(occ.weight));
            next_cs < r_rhs && unblocked_coverers.get(occ.row).copied().unwrap_or(0) == 0
        })
    })
}

pub(super) fn run_greedy_and_prune(
    model: &cover_model::CoverModel,
    rc: &[f64],
    row_weights: Option<&[f64]>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> CoverSolution {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut selected = vec![false; n_cov];
    let mut cov_sum = vec![0_i128; m_cov];
    let mut rem_def = vec![0_i128; m_cov];
    let mut uncovered_count = 0_usize;
    let init_ops: usize = model
        .cover_rows
        .iter()
        .map(|r| r.terms.len().max(1))
        .sum::<usize>()
        .saturating_mul(3)
        .saturating_add(n_cov.saturating_mul(2))
        .saturating_add(m_pack);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(init_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    for (r_idx, r_spec) in model.cover_rows.iter().enumerate() {
        let mut init_cov = 0_i128;
        for &t in &r_spec.terms {
            if !t.sense_one {
                init_cov = init_cov.saturating_add(i128::from(t.weight));
            }
        }
        if let Some(cs) = cov_sum.get_mut(r_idx) {
            *cs = init_cov;
        }
        let def = i128::from(r_spec.rhs).saturating_sub(init_cov).max(0);
        if let Some(ds) = rem_def.get_mut(r_idx) {
            *ds = def;
        }
        if def > 0 {
            uncovered_count = uncovered_count.saturating_add(1);
        }
    }

    let mut rem_slack: Vec<i64> = model.pack_rows.iter().map(|p| p.cap).collect();
    let mut pack_cursor = vec![0_usize; m_pack];
    let mut pack_blocked = vec![0_u32; n_cov];
    let mut unblocked_coverers = vec![0_usize; m_cov];
    let mut forced_queue = Vec::new();

    for (p_idx, p_spec) in model.pack_rows.iter().enumerate() {
        let cap = p_spec.cap;
        while let Some(&(col, w)) = pack_cursor
            .get(p_idx)
            .and_then(|&cur| p_spec.terms.get(cur))
        {
            if w <= cap {
                break;
            }
            if let Some(cur) = pack_cursor.get_mut(p_idx) {
                *cur = cur.saturating_add(1);
            }
            if let Some(pb) = pack_blocked.get_mut(col) {
                *pb = pb.saturating_add(1);
            }
        }
    }

    for (r_idx, r_spec) in model.cover_rows.iter().enumerate() {
        let mut cnt = 0_usize;
        for &t in &r_spec.terms {
            if t.sense_one && pack_blocked.get(t.col).copied().unwrap_or(0) == 0 {
                cnt = cnt.saturating_add(1);
            }
        }
        if let Some(slot) = unblocked_coverers.get_mut(r_idx) {
            *slot = cnt;
        }
        if cnt == 1 && rem_def.get(r_idx).copied().unwrap_or(0) > 0 {
            forced_queue.push(r_idx);
        }
    }

    let mut gain = vec![0_i64; n_cov];
    let mut weighted_gain = vec![0.0_f64; n_cov];
    let mut col_ver = vec![0_u32; n_cov];
    let mut heap = BinaryHeap::with_capacity(n_cov);
    for col in 0..n_cov {
        let mut g = 0_i64;
        let mut wg = 0.0_f64;
        if let Some(adj) = model.col_cover_rows.get(col) {
            for &occ in adj {
                if occ.sense_one {
                    let def = rem_def.get(occ.row).copied().unwrap_or(0);
                    let contrib =
                        i64::try_from(i128::from(occ.weight).min(def)).unwrap_or(i64::MAX);
                    g = g.saturating_add(contrib);
                    let rw = row_weights
                        .and_then(|w| w.get(occ.row).copied())
                        .unwrap_or(1.0);
                    wg += (contrib as f64) * rw;
                }
            }
        }
        if let Some(slot) = gain.get_mut(col) {
            *slot = g;
        }
        if let Some(wslot) = weighted_gain.get_mut(col) {
            *wslot = wg;
        }
        if g > 0
            && let Some(&orig_slot) = model.cover_cols.get(col)
        {
            let r_c = rc.get(col).copied().unwrap_or(0.0);
            let o_c = model.costs.get(col).copied().unwrap_or(0.0);
            heap.push(GreedyCandidate {
                unblocked: pack_blocked.get(col).copied().unwrap_or(0) == 0,
                score: greedy_score(r_c, wg),
                gain: g,
                orig_cost: o_c,
                col_idx: col,
                orig_slot,
                ver: 0,
            });
        }
    }

    while uncovered_count > 0 && !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut picked: Option<usize> = None;
        while let Some(f_row) = forced_queue.pop() {
            if rem_def.get(f_row).copied().unwrap_or(0) <= 0 {
                continue;
            }
            if let Some(r_spec) = model.cover_rows.get(f_row) {
                for &t in &r_spec.terms {
                    if t.sense_one
                        && !selected.get(t.col).copied().unwrap_or(true)
                        && pack_blocked.get(t.col).copied().unwrap_or(1) == 0
                        && gain.get(t.col).copied().unwrap_or(0) > 0
                    {
                        picked = Some(t.col);
                        break;
                    }
                }
            }
            if picked.is_some() {
                break;
            }
        }

        if picked.is_none() {
            let mut fallback_pick: Option<usize> = None;
            while let Some(top) = heap.pop() {
                let cur_ver = col_ver.get(top.col_idx).copied().unwrap_or(u32::MAX);
                let cur_sel = selected.get(top.col_idx).copied().unwrap_or(true);
                let cur_gain = gain.get(top.col_idx).copied().unwrap_or(0);
                if top.ver == cur_ver && !cur_sel && cur_gain > 0 {
                    if breaks_blocked_complement(model, top.col_idx, &cov_sum, &unblocked_coverers)
                    {
                        if fallback_pick.is_none() {
                            fallback_pick = Some(top.col_idx);
                        }
                        continue;
                    }
                    picked = Some(top.col_idx);
                    break;
                }
            }
            if picked.is_none() {
                picked = fallback_pick;
            }
        }

        let Some(chosen) = picked else {
            break;
        };

        if let Some(s) = selected.get_mut(chosen) {
            *s = true;
        }
        let chosen_was_unblocked = pack_blocked.get(chosen).copied().unwrap_or(0) == 0;
        let mut ops = 1_u64;

        if chosen_was_unblocked && let Some(adj) = model.col_cover_rows.get(chosen) {
            for &occ in adj {
                if occ.sense_one
                    && let Some(uc) = unblocked_coverers.get_mut(occ.row)
                {
                    *uc = uc.saturating_sub(1);
                    if *uc == 1 && rem_def.get(occ.row).copied().unwrap_or(0) > 0 {
                        forced_queue.push(occ.row);
                    }
                }
            }
        }

        if let Some(adj) = model.col_cover_rows.get(chosen) {
            for &occ in adj {
                let r_idx = occ.row;
                let signed_delta = if occ.sense_one {
                    i128::from(occ.weight)
                } else {
                    -i128::from(occ.weight)
                };
                let new_cs = cov_sum
                    .get(r_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(signed_delta);
                if let Some(cs) = cov_sum.get_mut(r_idx) {
                    *cs = new_cs;
                }
                let old_def = rem_def.get(r_idx).copied().unwrap_or(0);
                let rhs = i128::from(model.cover_rows.get(r_idx).map_or(0, |r| r.rhs));
                let new_def = rhs.saturating_sub(new_cs).max(0);
                if old_def == new_def {
                    continue;
                }
                if let Some(dslot) = rem_def.get_mut(r_idx) {
                    *dslot = new_def;
                }
                if old_def > 0 && new_def == 0 {
                    uncovered_count = uncovered_count.saturating_sub(1);
                } else if old_def == 0 && new_def > 0 {
                    uncovered_count = uncovered_count.saturating_add(1);
                    if unblocked_coverers.get(r_idx).copied().unwrap_or(0) == 1 {
                        forced_queue.push(r_idx);
                    }
                }
                if let Some(r_spec) = model.cover_rows.get(r_idx) {
                    ops = ops.saturating_add(u64::try_from(r_spec.terms.len()).unwrap_or(1));
                    let rw = row_weights
                        .and_then(|w| w.get(r_idx).copied())
                        .unwrap_or(1.0);
                    for &ot in &r_spec.terms {
                        if !ot.sense_one || selected.get(ot.col).copied().unwrap_or(true) {
                            continue;
                        }
                        let w128 = i128::from(ot.weight);
                        let delta_g =
                            i64::try_from(w128.min(new_def).saturating_sub(w128.min(old_def)))
                                .unwrap_or(i64::MAX);
                        if delta_g == 0 {
                            continue;
                        }
                        let new_g = gain
                            .get(ot.col)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(delta_g)
                            .max(0);
                        if let Some(gslot) = gain.get_mut(ot.col) {
                            *gslot = new_g;
                        }
                        let new_wg = (weighted_gain.get(ot.col).copied().unwrap_or(0.0)
                            + (delta_g as f64) * rw)
                            .max(0.0);
                        if let Some(wgslot) = weighted_gain.get_mut(ot.col) {
                            *wgslot = new_wg;
                        }
                        let next_ver = col_ver.get(ot.col).copied().unwrap_or(0).saturating_add(1);
                        if let Some(vslot) = col_ver.get_mut(ot.col) {
                            *vslot = next_ver;
                        }
                        if new_g > 0
                            && let Some(&orig_slot) = model.cover_cols.get(ot.col)
                        {
                            let r_c = rc.get(ot.col).copied().unwrap_or(0.0);
                            let o_c = model.costs.get(ot.col).copied().unwrap_or(0.0);
                            heap.push(GreedyCandidate {
                                unblocked: pack_blocked.get(ot.col).copied().unwrap_or(0) == 0,
                                score: greedy_score(r_c, new_wg),
                                gain: new_g,
                                orig_cost: o_c,
                                col_idx: ot.col,
                                orig_slot,
                                ver: next_ver,
                            });
                        }
                    }
                }
            }
        }

        if let Some(p_adj) = model.col_pack_rows.get(chosen) {
            for &(p_idx, weight) in p_adj {
                let new_slack = rem_slack
                    .get(p_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(weight);
                if let Some(sslot) = rem_slack.get_mut(p_idx) {
                    *sslot = new_slack;
                }
                if let Some(p_spec) = model.pack_rows.get(p_idx) {
                    while let Some(&(other, w)) = pack_cursor
                        .get(p_idx)
                        .and_then(|&cur| p_spec.terms.get(cur))
                    {
                        if w <= new_slack {
                            break;
                        }
                        if let Some(cur) = pack_cursor.get_mut(p_idx) {
                            *cur = cur.saturating_add(1);
                        }
                        ops = ops.saturating_add(1);
                        if selected.get(other).copied().unwrap_or(true) {
                            continue;
                        }
                        let prev_b = pack_blocked.get(other).copied().unwrap_or(0);
                        if let Some(pb) = pack_blocked.get_mut(other) {
                            *pb = pb.saturating_add(1);
                        }
                        if prev_b == 0 {
                            if let Some(c_adj) = model.col_cover_rows.get(other) {
                                for &occ in c_adj {
                                    if occ.sense_one
                                        && let Some(uc) = unblocked_coverers.get_mut(occ.row)
                                    {
                                        *uc = uc.saturating_sub(1);
                                        if *uc == 1
                                            && rem_def.get(occ.row).copied().unwrap_or(0) > 0
                                        {
                                            forced_queue.push(occ.row);
                                        }
                                    }
                                }
                            }
                            let cur_g = gain.get(other).copied().unwrap_or(0);
                            if cur_g > 0
                                && let Some(&orig_slot) = model.cover_cols.get(other)
                            {
                                let next_ver =
                                    col_ver.get(other).copied().unwrap_or(0).saturating_add(1);
                                if let Some(vslot) = col_ver.get_mut(other) {
                                    *vslot = next_ver;
                                }
                                let r_c = rc.get(other).copied().unwrap_or(0.0);
                                let o_c = model.costs.get(other).copied().unwrap_or(0.0);
                                let cur_wg =
                                    weighted_gain.get(other).copied().unwrap_or(cur_g as f64);
                                heap.push(GreedyCandidate {
                                    unblocked: false,
                                    score: greedy_score(r_c, cur_wg),
                                    gain: cur_g,
                                    orig_cost: o_c,
                                    col_idx: other,
                                    orig_slot,
                                    ver: next_ver,
                                });
                            }
                        }
                    }
                }
            }
        }
        frame.record(clock::CounterFamily::Polish, ops);
    }

    // Two-phase 1-drop redundancy pruning:
    // 1. Resolve any violated packing / set-partitioning rows first.
    // 2. Eliminate remaining redundant selections in descending objective-improvement order.
    let mut sel_cols: Vec<usize> = (0..n_cov)
        .filter(|&c| selected.get(c).copied().unwrap_or(false))
        .collect();

    let can_drop = |col: usize, cov_sum: &[i128]| -> bool {
        model.col_cover_rows.get(col).is_some_and(|adj| {
            adj.iter().all(|&occ| {
                if !occ.sense_one {
                    return true;
                }
                let cs = cov_sum.get(occ.row).copied().unwrap_or(0);
                let rhs = i128::from(model.cover_rows.get(occ.row).map_or(0, |r| r.rhs));
                cs.saturating_sub(i128::from(occ.weight)) >= rhs
            })
        })
    };
    let apply_drop =
        |col: usize, selected: &mut [bool], cov_sum: &mut [i128], rem_slack: &mut [i64]| {
            if let Some(s) = selected.get_mut(col) {
                *s = false;
            }
            if let Some(adj) = model.col_cover_rows.get(col) {
                for &occ in adj {
                    let delta = if occ.sense_one {
                        -i128::from(occ.weight)
                    } else {
                        i128::from(occ.weight)
                    };
                    if let Some(cs) = cov_sum.get_mut(occ.row) {
                        *cs = cs.saturating_add(delta);
                    }
                }
            }
            if let Some(p_adj) = model.col_pack_rows.get(col) {
                for &(p_idx, weight) in p_adj {
                    if let Some(ss) = rem_slack.get_mut(p_idx) {
                        *ss = ss.saturating_add(weight);
                    }
                }
            }
        };

    if rem_slack.iter().any(|&s| s < 0) {
        sel_cols.sort_by(|&a, &b| {
            let viol_a = model.col_pack_rows.get(a).map_or(0_usize, |adj| {
                adj.iter()
                    .filter(|&&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
                    .count()
            });
            let viol_b = model.col_pack_rows.get(b).map_or(0_usize, |adj| {
                adj.iter()
                    .filter(|&&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
                    .count()
            });
            let ca = model.costs.get(a).copied().unwrap_or(0.0);
            let cb = model.costs.get(b).copied().unwrap_or(0.0);
            viol_b
                .cmp(&viol_a)
                .then_with(|| cb.total_cmp(&ca))
                .then_with(|| b.cmp(&a))
        });
        for &col in &sel_cols {
            if frame.is_expired() {
                break;
            }
            let hits_viol = model.col_pack_rows.get(col).is_some_and(|adj| {
                adj.iter()
                    .any(|&(p, _)| rem_slack.get(p).copied().unwrap_or(0) < 0)
            });
            if hits_viol && can_drop(col, &cov_sum) {
                apply_drop(col, &mut selected, &mut cov_sum, &mut rem_slack);
            }
        }
    }

    sel_cols.sort_by(|&a, &b| {
        let ca = model.costs.get(a).copied().unwrap_or(0.0);
        let cb = model.costs.get(b).copied().unwrap_or(0.0);
        let id_a = model.cover_cols.get(a).copied();
        let id_b = model.cover_cols.get(b).copied();
        cb.total_cmp(&ca).then_with(|| id_b.cmp(&id_a))
    });
    for col in sel_cols {
        if frame.is_expired() {
            break;
        }
        if !selected.get(col).copied().unwrap_or(false) {
            continue;
        }
        let cost = model.costs.get(col).copied().unwrap_or(0.0);
        if cost < 0.0 {
            continue;
        }
        if can_drop(col, &cov_sum) {
            apply_drop(col, &mut selected, &mut cov_sum, &mut rem_slack);
        }
        frame.record(
            clock::CounterFamily::Polish,
            model
                .col_cover_rows
                .get(col)
                .map_or(1, |adj| u64::try_from(adj.len()).unwrap_or(1).max(1)),
        );
    }

    let cover_violations = cov_sum
        .iter()
        .zip(&model.cover_rows)
        .filter(|&(&cs, r)| cs < i128::from(r.rhs))
        .count();
    let pack_violations = rem_slack.iter().filter(|&&s| s < 0).count();
    let orig_obj: f64 = selected
        .iter()
        .enumerate()
        .filter(|&(_, &on)| on)
        .map(|(c, _)| model.costs.get(c).copied().unwrap_or(0.0))
        .sum();

    CoverSolution {
        selected,
        cover_violations,
        pack_violations,
        orig_obj,
    }
}
