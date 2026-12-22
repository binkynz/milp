//! Compact cover and packing submodel extraction for set-covering primal heuristics.

use std::collections::BTreeSet;

use milp_core::{clock, problem};
use milp_model::kernel::{model, structure, trail};

use super::extract;
use crate::verify;

#[derive(Clone, Copy, Debug)]
pub(super) struct CoverTerm {
    pub(super) col: usize,
    pub(super) sense_one: bool,
    pub(super) weight: i64,
}

#[derive(Clone, Debug)]
pub(super) struct CoverRow {
    pub(super) terms: Vec<CoverTerm>,
    pub(super) rhs: i64,
}

#[derive(Clone, Debug)]
pub(super) struct PackRow {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) cap: i64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CoverColOcc {
    pub(super) row: usize,
    pub(super) sense_one: bool,
    pub(super) weight: i64,
}

pub(super) struct DemandRowInfo {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) rhs: i64,
}

pub(super) struct CapRowInfo {
    pub(super) orig_linear_row: usize,
    pub(super) bin_col_slot: usize,
    pub(super) bin_cap: i64,
    pub(super) rhs_offset: i64,
    pub(super) terms: Vec<(usize, i64)>,
}

pub(super) struct RawCoverRow {
    pub(super) terms: Vec<CoverTerm>,
    pub(super) rhs: i64,
    pub(super) orig_linear_row: Option<usize>,
}

pub(super) struct RawPackRow {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) cap: i64,
    pub(super) orig_linear_row: Option<usize>,
}

pub(super) struct CoverModel {
    pub(super) cover_cols: Vec<usize>,
    pub(super) col_to_local: Vec<Option<usize>>,
    pub(super) costs: Vec<f64>,
    pub(super) cover_rows: Vec<CoverRow>,
    pub(super) pack_rows: Vec<PackRow>,
    pub(super) cover_row_duals: Vec<f64>,
    pub(super) pack_row_duals: Vec<f64>,
    pub(super) col_cover_rows: Vec<Vec<CoverColOcc>>,
    pub(super) col_pack_rows: Vec<Vec<(usize, i64)>>,
}

impl CoverModel {
    pub(super) fn extract(
        km: &model::Model,
        st: &structure::Structure,
        local_boxes: Option<&[trail::ColBox]>,
        active_slot: usize,
        row_duals: Option<&[f64]>,
        frame: &mut clock::ClockFrame<'_>,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let cols = km.columns();
        let mut is_unfixed_bin = vec![false; ncols];
        let mut fixed_val: Vec<Option<i64>> = vec![None; ncols];
        let mut free_bins = 0_usize;

        for (c, spec) in cols.iter().enumerate() {
            if (c & 63) == 0 {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    return None;
                }
                frame.record(clock::CounterFamily::Detection, 8);
            }
            let cbox = local_boxes
                .and_then(|lb| lb.get(c))
                .copied()
                .unwrap_or(trail::ColBox {
                    lower: spec.lower,
                    upper: spec.upper,
                    integrality: spec.integrality,
                });
            if let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite())
                && lo == hi
            {
                if let Some(fv) = fixed_val.get_mut(c) {
                    *fv = Some(lo);
                }
                continue;
            }
            if spec.binary
                && cbox.lower.finite().unwrap_or(0) <= 0
                && cbox.upper.finite().unwrap_or(1) >= 1
            {
                if let Some(b) = is_unfixed_bin.get_mut(c) {
                    *b = true;
                }
                free_bins = free_bins.saturating_add(1);
            }
        }

        if free_bins == 0 {
            return None;
        }

        let mut vub_of: Vec<Option<(usize, i128, i128)>> = vec![None; ncols];
        for (c, spec) in cols.iter().enumerate() {
            if (c & 63) == 0 {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    return None;
                }
                frame.record(clock::CounterFamily::Detection, 4);
            }
            for vub in st.vubs.entries_of(spec.id) {
                if vub.factor > 0
                    && is_unfixed_bin
                        .get(vub.binary.slot())
                        .copied()
                        .unwrap_or(false)
                {
                    if let Some(slot) = vub_of.get_mut(c) {
                        *slot = Some((vub.binary.slot(), vub.factor, vub.offset));
                    }
                    break;
                }
            }
        }

        let mut raw_covers: Vec<RawCoverRow> = Vec::new();
        let mut raw_packs: Vec<RawPackRow> = Vec::new();
        let mut demand_infos: Vec<DemandRowInfo> = Vec::new();
        let mut cap_infos: Vec<CapRowInfo> = Vec::new();
        let mut x_cap_count = vec![0_u32; ncols];
        let mut x_demand_count = vec![0_u32; ncols];
        let mut x_cap_coeff: Vec<Option<(usize, i64)>> = vec![None; ncols];

        for (r, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            let raw_terms = km.linear_terms(r);
            if raw_terms.is_empty() {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(raw_terms.len().div_ceil(8)).unwrap_or(1),
            );
            let Some(stripped) =
                extract::strip_fixed_terms(row.range.bounds(), raw_terms, &fixed_val, |c| c)
            else {
                continue;
            };
            let lo_eff = stripped.lo_eff;
            let hi_eff = stripped.hi_eff;
            let unfixed = stripped.unfixed;
            if unfixed.is_empty() {
                continue;
            }

            let all_bins = unfixed
                .iter()
                .all(|&(s, _)| is_unfixed_bin.get(s).copied().unwrap_or(false));
            if all_bins {
                extract::extract_pure_binary_row(
                    r,
                    &unfixed,
                    lo_eff,
                    hi_eff,
                    &mut raw_covers,
                    &mut raw_packs,
                );
                continue;
            }

            // Try VUB cover projection and demand recording on positive/negative demand rows.
            if let Some(lo) = lo_eff
                && lo >= 1
                && unfixed.iter().all(|&(_, a)| a > 0)
            {
                if let Some((proj, rhs)) =
                    extract::project_vub_cover(&unfixed, lo, &vub_of, &is_unfixed_bin)
                {
                    raw_covers.push(RawCoverRow {
                        terms: proj
                            .into_iter()
                            .map(|(col, weight)| CoverTerm {
                                col,
                                sense_one: true,
                                weight,
                            })
                            .collect(),
                        rhs,
                        orig_linear_row: Some(r),
                    });
                }
                let all_nonneg_nonbin = unfixed.iter().all(|&(s, _)| {
                    !is_unfixed_bin.get(s).copied().unwrap_or(false)
                        && cols
                            .get(s)
                            .is_some_and(|cs| cs.lower.finite().is_some_and(|l| l >= 0))
                });
                if all_nonneg_nonbin && let Ok(rhs_i64) = i64::try_from(lo) {
                    for &(s, _) in &unfixed {
                        if let Some(cnt) = x_demand_count.get_mut(s) {
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                    demand_infos.push(DemandRowInfo {
                        terms: unfixed.clone(),
                        rhs: rhs_i64,
                    });
                }
            } else if let Some(hi) = hi_eff
                && hi <= -1
                && unfixed.iter().all(|&(_, a)| a < 0)
                && let Some(neg_rhs) = hi.checked_neg()
            {
                let neg_terms: Option<Vec<(usize, i64)>> = unfixed
                    .iter()
                    .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
                    .collect();
                if let Some(nt) = neg_terms {
                    if let Some((proj, rhs)) =
                        extract::project_vub_cover(&nt, neg_rhs, &vub_of, &is_unfixed_bin)
                    {
                        raw_covers.push(RawCoverRow {
                            terms: proj
                                .into_iter()
                                .map(|(col, weight)| CoverTerm {
                                    col,
                                    sense_one: true,
                                    weight,
                                })
                                .collect(),
                            rhs,
                            orig_linear_row: Some(r),
                        });
                    }
                    let all_nonneg_nonbin = nt.iter().all(|&(s, _)| {
                        !is_unfixed_bin.get(s).copied().unwrap_or(false)
                            && cols
                                .get(s)
                                .is_some_and(|cs| cs.lower.finite().is_some_and(|l| l >= 0))
                    });
                    if all_nonneg_nonbin && let Ok(rhs_i64) = i64::try_from(neg_rhs) {
                        for &(s, _) in &nt {
                            if let Some(cnt) = x_demand_count.get_mut(s) {
                                *cnt = cnt.saturating_add(1);
                            }
                        }
                        demand_infos.push(DemandRowInfo {
                            terms: nt,
                            rhs: rhs_i64,
                        });
                    }
                }
            }

            // Detect single-binary capacity rows `sum_k w_k x_k <= C u + rhs_offset`.
            if unfixed.len() >= 2 {
                if let Some(hi) = hi_eff
                    && let Some(cap_info) =
                        extract::detect_single_bin_cap_row(r, &unfixed, hi, &is_unfixed_bin, cols)
                {
                    extract::record_cap_row(
                        cap_info,
                        &mut cap_infos,
                        &mut x_cap_count,
                        &mut x_cap_coeff,
                    );
                } else if let Some(lo) = lo_eff
                    && let Some(neg_lo) = lo.checked_neg()
                    && let Some(neg_terms) = unfixed
                        .iter()
                        .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
                        .collect::<Option<Vec<(usize, i64)>>>()
                    && let Some(cap_info) = extract::detect_single_bin_cap_row(
                        r,
                        &neg_terms,
                        neg_lo,
                        &is_unfixed_bin,
                        cols,
                    )
                {
                    extract::record_cap_row(
                        cap_info,
                        &mut cap_infos,
                        &mut x_cap_count,
                        &mut x_cap_coeff,
                    );
                }
            }
        }

        // Synthesize exact binary capacity-surrogate cover rows across disjoint demand+cap pairs.
        extract::synthesize_capacity_surrogate(
            &demand_infos,
            &cap_infos,
            &x_demand_count,
            &x_cap_count,
            &x_cap_coeff,
            &mut raw_covers,
        );

        // Ingest native cardinality constraints (`AtLeast`/`Equal` -> cover, `AtMost`/`Equal` -> pack).
        for (slot, card) in km.cardinalities().iter().enumerate() {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            let cols_slice = km.cardinality_columns(slot);
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(cols_slice.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let bin_slots: Vec<usize> = cols_slice
                .iter()
                .map(|c| c.slot())
                .filter(|&s| s < ncols && is_unfixed_bin.get(s).copied().unwrap_or(false))
                .collect();
            let fixed_ones = cols_slice
                .iter()
                .filter(|c| {
                    fixed_val
                        .get(c.slot())
                        .copied()
                        .flatten()
                        .is_some_and(|v| v > 0)
                })
                .count();
            let Ok(fixed_u32) = u32::try_from(fixed_ones) else {
                continue;
            };
            let Some(rem_rhs) = card.rhs.checked_sub(fixed_u32) else {
                continue;
            };
            if bin_slots.is_empty() {
                continue;
            }
            if matches!(
                card.sense,
                problem::constraint::CardinalitySense::AtLeast
                    | problem::constraint::CardinalitySense::Equal
            ) && rem_rhs > 0
            {
                raw_covers.push(RawCoverRow {
                    terms: bin_slots
                        .iter()
                        .map(|&col| CoverTerm {
                            col,
                            sense_one: true,
                            weight: 1,
                        })
                        .collect(),
                    rhs: i64::from(rem_rhs),
                    orig_linear_row: None,
                });
            }
            if matches!(
                card.sense,
                problem::constraint::CardinalitySense::AtMost
                    | problem::constraint::CardinalitySense::Equal
            ) {
                raw_packs.push(RawPackRow {
                    terms: bin_slots.into_iter().map(|col| (col, 1)).collect(),
                    cap: i64::from(rem_rhs),
                    orig_linear_row: None,
                });
            }
        }

        if raw_covers.is_empty() {
            return None;
        }

        let mut cover_col_set = BTreeSet::new();
        for rc in &raw_covers {
            for &t in &rc.terms {
                cover_col_set.insert(t.col);
            }
        }
        let cover_cols: Vec<usize> = cover_col_set.into_iter().collect();
        let n_cov = cover_cols.len();
        if n_cov == 0 {
            return None;
        }
        frame.record(
            clock::CounterFamily::Detection,
            u64::try_from(n_cov.saturating_add(ncols).div_ceil(8).max(1)).unwrap_or(1),
        );

        let mut col_to_local = vec![None; ncols];
        for (local, &orig) in cover_cols.iter().enumerate() {
            if let Some(dst) = col_to_local.get_mut(orig) {
                *dst = Some(local);
            }
        }
        let raw_costs = verify::objective_coeffs_f64_at(km, active_slot);
        let costs: Vec<f64> = cover_cols
            .iter()
            .map(|&orig| raw_costs.get(orig).copied().unwrap_or(0.0))
            .collect();

        let lookup_dual = |orig_row: Option<usize>| -> f64 {
            orig_row
                .and_then(|lin_r| row_duals.and_then(|ds| ds.get(lin_r).copied()))
                .filter(|v| v.is_finite())
                .map_or(0.0, f64::abs)
        };
        let mut cover_rows = Vec::with_capacity(raw_covers.len());
        let mut cover_row_duals = Vec::with_capacity(raw_covers.len());
        let mut col_cover_rows = vec![Vec::new(); n_cov];
        for rc in raw_covers {
            let r_idx = cover_rows.len();
            let mut local_terms = Vec::with_capacity(rc.terms.len());
            let mut max_lhs = 0_i128;
            for t in rc.terms {
                if t.weight <= 0 {
                    continue;
                }
                if let Some(Some(local)) = col_to_local.get(t.col).copied() {
                    local_terms.push(CoverTerm {
                        col: local,
                        sense_one: t.sense_one,
                        weight: t.weight,
                    });
                    max_lhs = max_lhs.saturating_add(i128::from(t.weight));
                    if let Some(adj) = col_cover_rows.get_mut(local) {
                        adj.push(CoverColOcc {
                            row: r_idx,
                            sense_one: t.sense_one,
                            weight: t.weight,
                        });
                    }
                }
            }
            if local_terms.is_empty() || max_lhs < i128::from(rc.rhs) {
                return None;
            }
            cover_row_duals.push(lookup_dual(rc.orig_linear_row));
            cover_rows.push(CoverRow {
                terms: local_terms,
                rhs: rc.rhs,
            });
        }

        let mut pack_rows = Vec::new();
        let mut pack_row_duals = Vec::new();
        let mut col_pack_rows = vec![Vec::new(); n_cov];
        for rp in raw_packs {
            let mut local_terms = Vec::new();
            for (orig, weight) in rp.terms {
                if weight <= 0 {
                    continue;
                }
                if let Some(Some(local)) = col_to_local.get(orig).copied() {
                    local_terms.push((local, weight));
                }
            }
            if local_terms.is_empty() {
                continue;
            }
            let sum_w: i128 = local_terms.iter().map(|&(_, w)| i128::from(w)).sum();
            if sum_w <= i128::from(rp.cap) {
                continue;
            }
            local_terms.sort_by(|(la, wa), (lb, wb)| wb.cmp(wa).then_with(|| la.cmp(lb)));
            let p_idx = pack_rows.len();
            for &(local, weight) in &local_terms {
                if let Some(adj) = col_pack_rows.get_mut(local) {
                    adj.push((p_idx, weight));
                }
            }
            pack_row_duals.push(lookup_dual(rp.orig_linear_row));
            pack_rows.push(PackRow {
                terms: local_terms,
                cap: rp.cap,
            });
        }
        let csr_ops: usize = cover_rows
            .iter()
            .map(|r| r.terms.len().max(1))
            .sum::<usize>()
            .saturating_add(pack_rows.iter().map(|p| p.terms.len().max(1)).sum());
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(csr_ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        Some(Self {
            cover_cols,
            col_to_local,
            costs,
            cover_rows,
            pack_rows,
            cover_row_duals,
            pack_row_duals,
            col_cover_rows,
            col_pack_rows,
        })
    }
}
