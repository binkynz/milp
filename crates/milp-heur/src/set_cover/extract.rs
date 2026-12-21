//! Extraction of set-covering and packing rows from linear constraints.

use std::collections::{BTreeMap, BTreeSet};

use milp_model::kernel::model;

use super::cover_model;

pub(super) struct StrippedRow<C> {
    pub(super) lo_eff: Option<i128>,
    pub(super) hi_eff: Option<i128>,
    pub(super) unfixed: Vec<(usize, C)>,
}

pub(super) fn strip_fixed_terms<C>(
    bounds: (Option<i64>, Option<i64>),
    terms: &[model::CsrTerm],
    fixed_val: &[Option<i64>],
    map_coeff: impl Fn(i64) -> C,
) -> Option<StrippedRow<C>> {
    let mut lo_eff = bounds.0.map(i128::from);
    let mut hi_eff = bounds.1.map(i128::from);
    let mut unfixed = Vec::new();
    for term in terms {
        if term.coeff == 0 {
            continue;
        }
        let slot = term.column.slot();
        if let Some(fv) = fixed_val.get(slot).copied().flatten() {
            let prod = i128::from(term.coeff).checked_mul(i128::from(fv))?;
            lo_eff = lo_eff.and_then(|l| l.checked_sub(prod));
            hi_eff = hi_eff.and_then(|h| h.checked_sub(prod));
        } else {
            unfixed.push((slot, map_coeff(term.coeff)));
        }
    }

    Some(StrippedRow {
        lo_eff,
        hi_eff,
        unfixed,
    })
}

pub(super) fn extract_pure_binary_row(
    orig_row: usize,
    unfixed: &[(usize, i64)],
    lo_eff: Option<i128>,
    hi_eff: Option<i128>,
    raw_covers: &mut Vec<cover_model::RawCoverRow>,
    raw_packs: &mut Vec<cover_model::RawPackRow>,
) {
    let all_pos = unfixed.iter().all(|&(_, a)| a > 0);
    let all_neg = unfixed.iter().all(|&(_, a)| a < 0);
    if all_pos {
        if let Some(lo) = lo_eff
            && lo >= 1
            && let Ok(rhs) = i64::try_from(lo)
        {
            raw_covers.push(cover_model::RawCoverRow {
                terms: unfixed
                    .iter()
                    .map(|&(col, weight)| cover_model::CoverTerm {
                        col,
                        sense_one: true,
                        weight,
                    })
                    .collect(),
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
        if let Some(hi) = hi_eff
            && hi >= 0
            && let Ok(cap) = i64::try_from(hi)
        {
            raw_packs.push(cover_model::RawPackRow {
                terms: unfixed.to_vec(),
                cap,
                orig_linear_row: Some(orig_row),
            });
        }
        return;
    }

    if all_neg {
        let Some(nt) = unfixed
            .iter()
            .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
            .collect::<Option<Vec<(usize, i64)>>>()
        else {
            return;
        };
        if let Some(hi) = hi_eff
            && hi <= -1
            && let Some(rhs_i128) = hi.checked_neg()
            && let Ok(rhs) = i64::try_from(rhs_i128)
        {
            raw_covers.push(cover_model::RawCoverRow {
                terms: nt
                    .iter()
                    .map(|&(col, weight)| cover_model::CoverTerm {
                        col,
                        sense_one: true,
                        weight,
                    })
                    .collect(),
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
        if let Some(lo) = lo_eff
            && lo <= 0
            && let Some(cap_i128) = lo.checked_neg()
            && let Ok(cap) = i64::try_from(cap_i128)
        {
            raw_packs.push(cover_model::RawPackRow {
                terms: nt,
                cap,
                orig_linear_row: Some(orig_row),
            });
        }
        return;
    }

    // Mixed-sign pure-binary row: complement negative terms for `>= lo` and positive terms for `<= hi`.
    if let Some(lo) = lo_eff {
        let mut terms = Vec::with_capacity(unfixed.len());
        let mut neg_off = 0_i128;
        let mut ok = true;
        for &(col, coeff) in unfixed {
            if coeff > 0 {
                terms.push(cover_model::CoverTerm {
                    col,
                    sense_one: true,
                    weight: coeff,
                });
            } else if let Some(abs_w) = coeff.checked_neg() {
                terms.push(cover_model::CoverTerm {
                    col,
                    sense_one: false,
                    weight: abs_w,
                });
                neg_off = neg_off.saturating_add(i128::from(abs_w));
            } else {
                ok = false;
                break;
            }
        }
        if ok
            && let Some(shifted) = lo.checked_add(neg_off)
            && shifted >= 1
            && let Ok(rhs) = i64::try_from(shifted)
        {
            raw_covers.push(cover_model::RawCoverRow {
                terms,
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
    }

    if let Some(hi) = hi_eff
        && let Some(neg_hi) = hi.checked_neg()
    {
        let mut terms = Vec::with_capacity(unfixed.len());
        let mut neg_off = 0_i128;
        let mut ok = true;
        for &(col, coeff) in unfixed {
            let Some(nc) = coeff.checked_neg() else {
                ok = false;
                break;
            };
            if nc > 0 {
                terms.push(cover_model::CoverTerm {
                    col,
                    sense_one: true,
                    weight: nc,
                });
            } else if let Some(abs_w) = nc.checked_neg() {
                terms.push(cover_model::CoverTerm {
                    col,
                    sense_one: false,
                    weight: abs_w,
                });
                neg_off = neg_off.saturating_add(i128::from(abs_w));
            }
        }
        if ok
            && let Some(shifted) = neg_hi.checked_add(neg_off)
            && shifted >= 1
            && let Ok(rhs) = i64::try_from(shifted)
        {
            raw_covers.push(cover_model::RawCoverRow {
                terms,
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
    }
}

pub(super) fn project_vub_cover(
    terms: &[(usize, i64)],
    rhs: i128,
    vub_of: &[Option<(usize, i128, i128)>],
    is_unfixed_bin: &[bool],
) -> Option<(Vec<(usize, i64)>, i64)> {
    let mut agg: BTreeMap<usize, i128> = BTreeMap::new();
    let mut rhs_adj = rhs;
    for &(slot, coeff) in terms {
        let c = i128::from(coeff);
        if is_unfixed_bin.get(slot).copied().unwrap_or(false) {
            let slot_acc = agg.entry(slot).or_insert(0);
            *slot_acc = slot_acc.checked_add(c)?;
            continue;
        }
        let (bin_slot, factor, offset) = vub_of.get(slot).copied().flatten()?;
        let term_f = c.checked_mul(factor)?;
        let term_off = c.checked_mul(offset)?;
        rhs_adj = rhs_adj.checked_sub(term_off)?;
        let slot_acc = agg.entry(bin_slot).or_insert(0);
        *slot_acc = slot_acc.checked_add(term_f)?;
    }
    if rhs_adj <= 0 || agg.is_empty() {
        return None;
    }
    let rhs_i64 = i64::try_from(rhs_adj).ok()?;
    let out: Option<Vec<(usize, i64)>> = agg
        .into_iter()
        .filter(|&(_, a)| a > 0)
        .map(|(s, a)| i64::try_from(a).ok().map(|v| (s, v)))
        .collect();
    let vec = out?;
    (!vec.is_empty()).then_some((vec, rhs_i64))
}

pub(super) fn detect_single_bin_cap_row(
    orig_linear_row: usize,
    unfixed: &[(usize, i64)],
    hi: i128,
    is_unfixed_bin: &[bool],
    cols: &[model::ColumnSpec],
) -> Option<cover_model::CapRowInfo> {
    let mut bin_term: Option<(usize, i64)> = None;
    let mut pos_terms = Vec::new();
    for &(slot, coeff) in unfixed {
        if coeff < 0 && is_unfixed_bin.get(slot).copied().unwrap_or(false) {
            if bin_term.is_some() {
                return None;
            }
            let cap = coeff.checked_neg()?;
            bin_term = Some((slot, cap));
        } else if coeff > 0
            && !is_unfixed_bin.get(slot).copied().unwrap_or(false)
            && cols
                .get(slot)
                .is_some_and(|cs| cs.lower.finite().is_some_and(|l| l >= 0))
        {
            pos_terms.push((slot, coeff));
        } else {
            return None;
        }
    }
    let (bin_col_slot, bin_cap) = bin_term?;
    if pos_terms.is_empty() {
        return None;
    }
    let rhs_offset = i64::try_from(hi).ok()?;

    Some(cover_model::CapRowInfo {
        orig_linear_row,
        bin_col_slot,
        bin_cap,
        rhs_offset,
        terms: pos_terms,
    })
}

pub(super) fn record_cap_row(
    cap_info: cover_model::CapRowInfo,
    cap_infos: &mut Vec<cover_model::CapRowInfo>,
    x_cap_count: &mut [u32],
    x_cap_coeff: &mut [Option<(usize, i64)>],
) {
    let cap_idx = cap_infos.len();
    for &(xs, w) in &cap_info.terms {
        if let Some(cnt) = x_cap_count.get_mut(xs) {
            *cnt = cnt.saturating_add(1);
        }
        if let Some(slot) = x_cap_coeff.get_mut(xs) {
            *slot = Some((cap_idx, w));
        }
    }
    cap_infos.push(cap_info);
}

pub(super) fn synthesize_capacity_surrogate(
    demand_infos: &[cover_model::DemandRowInfo],
    cap_infos: &[cover_model::CapRowInfo],
    x_demand_count: &[u32],
    x_cap_count: &[u32],
    x_cap_coeff: &[Option<(usize, i64)>],
    raw_covers: &mut Vec<cover_model::RawCoverRow>,
) {
    if demand_infos.is_empty() || cap_infos.is_empty() {
        return;
    }
    let mut total_demand = 0_i128;
    let mut used_caps = BTreeSet::new();
    for d in demand_infos {
        let mut valid = !d.terms.is_empty();
        let mut min_w = i128::MAX;
        let mut row_caps = Vec::new();
        for &(xs, alpha) in &d.terms {
            if alpha <= 0
                || x_demand_count.get(xs).copied().unwrap_or(0) != 1
                || x_cap_count.get(xs).copied().unwrap_or(0) != 1
            {
                valid = false;
                break;
            }
            let Some(Some((cap_idx, w))) = x_cap_coeff.get(xs).copied() else {
                valid = false;
                break;
            };
            let term_lb = i128::from(w).saturating_mul(i128::from(d.rhs)) / i128::from(alpha);
            if term_lb <= 0 {
                valid = false;
                break;
            }
            min_w = min_w.min(term_lb);
            row_caps.push(cap_idx);
        }
        if valid && min_w > 0 && min_w < i128::MAX {
            total_demand = total_demand.saturating_add(min_w);
            for cidx in row_caps {
                used_caps.insert(cidx);
            }
        }
    }
    if total_demand > 0 && used_caps.len() >= 2 {
        let mut bin_caps: BTreeMap<usize, i128> = BTreeMap::new();
        let mut cap_rhs_adj = 0_i128;
        let mut orig_lin_row: Option<usize> = None;
        for cidx in used_caps {
            if let Some(ci) = cap_infos.get(cidx) {
                orig_lin_row.get_or_insert(ci.orig_linear_row);
                let entry = bin_caps.entry(ci.bin_col_slot).or_insert(0);
                *entry = entry.saturating_add(i128::from(ci.bin_cap));
                cap_rhs_adj = cap_rhs_adj.saturating_add(i128::from(ci.rhs_offset));
            }
        }
        let surr_rhs = total_demand.saturating_sub(cap_rhs_adj);
        if surr_rhs > 0
            && let Ok(rhs_i64) = i64::try_from(surr_rhs)
        {
            let terms_res: Option<Vec<cover_model::CoverTerm>> = bin_caps
                .into_iter()
                .filter(|&(_, c)| c > 0)
                .map(|(col, c)| {
                    i64::try_from(c).ok().map(|weight| cover_model::CoverTerm {
                        col,
                        sense_one: true,
                        weight,
                    })
                })
                .collect();
            if let Some(terms) = terms_res
                && terms.len() >= 2
            {
                raw_covers.push(cover_model::RawCoverRow {
                    terms,
                    rhs: rhs_i64,
                    orig_linear_row: orig_lin_row,
                });
            }
        }
    }
}
