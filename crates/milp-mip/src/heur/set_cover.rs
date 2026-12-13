//! Balas-Carrera dynamic Lagrangian primal heuristic for set-covering,
//! set-partitioning, and VUB-projected binary subproblems.
//!
//! Detects pure-binary covering/partitioning/packing rows, native cardinality
//! constraints, 2-variable VUB projections, and single-binary capacitated row
//! surrogates (`sum w_k x_k <= C u + offset` coupled with demand rows), builds
//! covers via `O(nnz log n)` heap-accelerated greedy selection with packing-aware
//! lookahead, applies two-phase 1-drop set-partitioning and cost-weighted
//! redundancy elimination, and refines multipliers via subgradient optimization
//! and core-cost perturbations.
//!
//! Follows Balas and Carrera (1996), *A Dynamic Subgradient-Based Branch-and-Bound
//! Procedure for Set Covering*, Operations Research 44(6):875-890, Caprara,
//! Fischetti, and Toth (1999), *A Heuristic Method for the Set Covering Problem*,
//! Operations Research 47(5):730-743, and Berthold (2014), *Primal Heuristics in
//! Mixed Integer Programming*, Springer.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::Arc;

use milp_core::{clock, problem, space};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

pub(crate) struct SetCoverSuiteOpts<'a> {
    pub(crate) cfg: SetCoverConfig,
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) row_duals: Option<&'a [f64]>,
}

/// Tuning parameters for [`run_set_cover`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetCoverConfig {
    /// Maximum Lagrangian subgradient multiplier updates per invocation (`usize::MAX` defers to `DetClock` / step decay).
    #[deprecated(note = "governed by DetClock budget and subgradient step decay")]
    pub max_subgradient_iters: usize,
    /// Minimum number of extracted covering/partition rows to activate search.
    pub min_cover_rows: usize,
}

impl Default for SetCoverConfig {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            max_subgradient_iters: usize::MAX,
            min_cover_rows: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CoverTerm {
    col: usize,
    sense_one: bool,
    weight: i64,
}

#[derive(Clone, Debug)]
struct CoverRow {
    terms: Vec<CoverTerm>,
    rhs: i64,
}

#[derive(Clone, Debug)]
struct PackRow {
    terms: Vec<(usize, i64)>,
    cap: i64,
}

#[derive(Clone, Copy, Debug)]
struct CoverColOcc {
    row: usize,
    sense_one: bool,
    weight: i64,
}

struct DemandRowInfo {
    terms: Vec<(usize, i64)>,
    rhs: i64,
}

struct CapRowInfo {
    orig_linear_row: usize,
    bin_col_slot: usize,
    bin_cap: i64,
    rhs_offset: i64,
    terms: Vec<(usize, i64)>,
}

struct RawCoverRow {
    terms: Vec<CoverTerm>,
    rhs: i64,
    orig_linear_row: Option<usize>,
}

struct RawPackRow {
    terms: Vec<(usize, i64)>,
    cap: i64,
    orig_linear_row: Option<usize>,
}

struct CoverModel {
    cover_cols: Vec<usize>,
    col_to_local: Vec<Option<usize>>,
    costs: Vec<f64>,
    cover_rows: Vec<CoverRow>,
    pack_rows: Vec<PackRow>,
    cover_row_duals: Vec<f64>,
    pack_row_duals: Vec<f64>,
    col_cover_rows: Vec<Vec<CoverColOcc>>,
    col_pack_rows: Vec<Vec<(usize, i64)>>,
}

impl CoverModel {
    fn extract(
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
        let raw_costs = verify::objective_coeffs_f64_at(km, active_slot);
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
                strip_fixed_terms(row.range.bounds(), raw_terms, &fixed_val, |c| c)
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
                extract_pure_binary_row(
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
                if let Some((proj, rhs)) = project_vub_cover(&unfixed, lo, &vub_of, &is_unfixed_bin)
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
                        project_vub_cover(&nt, neg_rhs, &vub_of, &is_unfixed_bin)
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
                        detect_single_bin_cap_row(r, &unfixed, hi, &is_unfixed_bin, cols)
                {
                    record_cap_row(cap_info, &mut cap_infos, &mut x_cap_count, &mut x_cap_coeff);
                } else if let Some(lo) = lo_eff
                    && let Some(neg_lo) = lo.checked_neg()
                    && let Some(neg_terms) = unfixed
                        .iter()
                        .map(|&(s, a)| a.checked_neg().map(|na| (s, na)))
                        .collect::<Option<Vec<(usize, i64)>>>()
                    && let Some(cap_info) =
                        detect_single_bin_cap_row(r, &neg_terms, neg_lo, &is_unfixed_bin, cols)
                {
                    record_cap_row(cap_info, &mut cap_infos, &mut x_cap_count, &mut x_cap_coeff);
                }
            }
        }

        // Synthesize exact binary capacity-surrogate cover rows across disjoint demand+cap pairs.
        synthesize_capacity_surrogate(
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

struct StrippedRow<C> {
    lo_eff: Option<i128>,
    hi_eff: Option<i128>,
    unfixed: Vec<(usize, C)>,
}

fn strip_fixed_terms<C>(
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

fn extract_pure_binary_row(
    orig_row: usize,
    unfixed: &[(usize, i64)],
    lo_eff: Option<i128>,
    hi_eff: Option<i128>,
    raw_covers: &mut Vec<RawCoverRow>,
    raw_packs: &mut Vec<RawPackRow>,
) {
    let all_pos = unfixed.iter().all(|&(_, a)| a > 0);
    let all_neg = unfixed.iter().all(|&(_, a)| a < 0);
    if all_pos {
        if let Some(lo) = lo_eff
            && lo >= 1
            && let Ok(rhs) = i64::try_from(lo)
        {
            raw_covers.push(RawCoverRow {
                terms: unfixed
                    .iter()
                    .map(|&(col, weight)| CoverTerm {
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
            raw_packs.push(RawPackRow {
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
            raw_covers.push(RawCoverRow {
                terms: nt
                    .iter()
                    .map(|&(col, weight)| CoverTerm {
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
            raw_packs.push(RawPackRow {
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
                terms.push(CoverTerm {
                    col,
                    sense_one: true,
                    weight: coeff,
                });
            } else if let Some(abs_w) = coeff.checked_neg() {
                terms.push(CoverTerm {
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
            raw_covers.push(RawCoverRow {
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
                terms.push(CoverTerm {
                    col,
                    sense_one: true,
                    weight: nc,
                });
            } else if let Some(abs_w) = nc.checked_neg() {
                terms.push(CoverTerm {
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
            raw_covers.push(RawCoverRow {
                terms,
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
    }
}

fn project_vub_cover(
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

fn detect_single_bin_cap_row(
    orig_linear_row: usize,
    unfixed: &[(usize, i64)],
    hi: i128,
    is_unfixed_bin: &[bool],
    cols: &[model::ColumnSpec],
) -> Option<CapRowInfo> {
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

    Some(CapRowInfo {
        orig_linear_row,
        bin_col_slot,
        bin_cap,
        rhs_offset,
        terms: pos_terms,
    })
}

fn record_cap_row(
    cap_info: CapRowInfo,
    cap_infos: &mut Vec<CapRowInfo>,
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

fn synthesize_capacity_surrogate(
    demand_infos: &[DemandRowInfo],
    cap_infos: &[CapRowInfo],
    x_demand_count: &[u32],
    x_cap_count: &[u32],
    x_cap_coeff: &[Option<(usize, i64)>],
    raw_covers: &mut Vec<RawCoverRow>,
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
            let terms_res: Option<Vec<CoverTerm>> = bin_caps
                .into_iter()
                .filter(|&(_, c)| c > 0)
                .map(|(col, c)| {
                    i64::try_from(c).ok().map(|weight| CoverTerm {
                        col,
                        sense_one: true,
                        weight,
                    })
                })
                .collect();
            if let Some(terms) = terms_res
                && terms.len() >= 2
            {
                raw_covers.push(RawCoverRow {
                    terms,
                    rhs: rhs_i64,
                    orig_linear_row: orig_lin_row,
                });
            }
        }
    }
}

#[derive(Clone, Copy)]
struct GreedyCandidate {
    unblocked: bool,
    score: f64,
    gain: i64,
    orig_cost: f64,
    col_idx: usize,
    orig_slot: usize,
    ver: u32,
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

fn greedy_score(rc: f64, weighted_gain: f64) -> f64 {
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
struct CoverSolution {
    selected: Vec<bool>,
    cover_violations: usize,
    pack_violations: usize,
    orig_obj: f64,
}

fn breaks_blocked_complement(
    model: &CoverModel,
    col: usize,
    cov_sum: &[i64],
    unblocked_coverers: &[usize],
) -> bool {
    model.col_cover_rows.get(col).is_some_and(|adj| {
        adj.iter().any(|&occ| {
            if occ.sense_one {
                return false;
            }
            let r_rhs = model.cover_rows.get(occ.row).map_or(0, |r| r.rhs);
            let cur_cs = cov_sum.get(occ.row).copied().unwrap_or(0);
            let next_cs = cur_cs.saturating_sub(occ.weight);
            next_cs < r_rhs && unblocked_coverers.get(occ.row).copied().unwrap_or(0) == 0
        })
    })
}

fn run_greedy_and_prune(
    model: &CoverModel,
    rc: &[f64],
    row_weights: Option<&[f64]>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> CoverSolution {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut selected = vec![false; n_cov];
    let mut cov_sum = vec![0_i64; m_cov];
    let mut rem_def = vec![0_i64; m_cov];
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
        let mut init_cov = 0_i64;
        for &t in &r_spec.terms {
            if !t.sense_one {
                init_cov = init_cov.saturating_add(t.weight);
            }
        }
        if let Some(cs) = cov_sum.get_mut(r_idx) {
            *cs = init_cov;
        }
        let def = r_spec.rhs.saturating_sub(init_cov).max(0);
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
                    let contrib = occ.weight.min(def);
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
                    occ.weight
                } else {
                    -occ.weight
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
                let rhs = model.cover_rows.get(r_idx).map_or(0, |r| r.rhs);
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
                        let delta_g = ot
                            .weight
                            .min(new_def)
                            .saturating_sub(ot.weight.min(old_def));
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

    let can_drop = |col: usize, cov_sum: &[i64]| -> bool {
        model.col_cover_rows.get(col).is_some_and(|adj| {
            adj.iter().all(|&occ| {
                if !occ.sense_one {
                    return true;
                }
                let cs = cov_sum.get(occ.row).copied().unwrap_or(0);
                let rhs = model.cover_rows.get(occ.row).map_or(0, |r| r.rhs);
                cs.saturating_sub(occ.weight) >= rhs
            })
        })
    };
    let apply_drop =
        |col: usize, selected: &mut [bool], cov_sum: &mut [i64], rem_slack: &mut [i64]| {
            if let Some(s) = selected.get_mut(col) {
                *s = false;
            }
            if let Some(adj) = model.col_cover_rows.get(col) {
                for &occ in adj {
                    let delta = if occ.sense_one {
                        -occ.weight
                    } else {
                        occ.weight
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
        .filter(|&(&cs, r)| cs < r.rhs)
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

fn initialize_multipliers(model: &CoverModel) -> (Vec<f64>, Vec<f64>) {
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();
    let mut lambda = vec![0.0_f64; m_cov];
    let mu = vec![0.0_f64; m_pack];

    // Balas-Carrera dual-greedy initialization (tightest rows first).
    let mut rem_c: Vec<f64> = model.costs.iter().map(|&c| c.max(0.0)).collect();
    let mut row_order: Vec<usize> = (0..m_cov).collect();
    row_order.sort_by(|&a, &b| {
        let la = model.cover_rows.get(a).map_or(0, |r| r.terms.len());
        let lb = model.cover_rows.get(b).map_or(0, |r| r.terms.len());
        la.cmp(&lb).then_with(|| a.cmp(&b))
    });
    for r_idx in row_order {
        let Some(r_spec) = model.cover_rows.get(r_idx) else {
            continue;
        };
        let mut min_u = f64::INFINITY;
        for &t in &r_spec.terms {
            if !t.sense_one || t.weight <= 0 {
                continue;
            }
            let c_rem = rem_c.get(t.col).copied().unwrap_or(0.0);
            let deg = (model
                .col_cover_rows
                .get(t.col)
                .map_or(1_usize, Vec::len)
                .max(1)) as f64;
            let ratio = c_rem / ((t.weight as f64) * deg);
            if ratio < min_u {
                min_u = ratio;
            }
        }
        if min_u.is_finite() && min_u > 0.0 {
            if let Some(lslot) = lambda.get_mut(r_idx) {
                *lslot = min_u;
            }
            for &t in &r_spec.terms {
                if t.sense_one
                    && let Some(rslot) = rem_c.get_mut(t.col)
                {
                    *rslot = (*rslot - min_u * (t.weight as f64)).max(0.0);
                }
            }
        }
    }

    (lambda, mu)
}

fn compute_reduced_costs(
    model: &CoverModel,
    lambda: &[f64],
    mu: &[f64],
    rc_out: &mut [f64],
    frame: &mut clock::ClockFrame<'_>,
) {
    let mut ops = 0_u64;
    for (col, slot) in rc_out.iter_mut().enumerate() {
        let mut rc = model.costs.get(col).copied().unwrap_or(0.0);
        if let Some(c_adj) = model.col_cover_rows.get(col) {
            ops = ops.saturating_add(u64::try_from(c_adj.len()).unwrap_or(0));
            for &occ in c_adj {
                let lam = lambda.get(occ.row).copied().unwrap_or(0.0);
                if occ.sense_one {
                    rc -= (occ.weight as f64) * lam;
                } else {
                    rc += (occ.weight as f64) * lam;
                }
            }
        }
        if let Some(p_adj) = model.col_pack_rows.get(col) {
            ops = ops.saturating_add(u64::try_from(p_adj.len()).unwrap_or(0));
            for &(p_idx, weight) in p_adj {
                rc += (weight as f64) * mu.get(p_idx).copied().unwrap_or(0.0);
            }
        }
        *slot = rc;
    }
    frame.record(
        clock::CounterFamily::Scan,
        ops.saturating_add(u64::try_from(rc_out.len()).unwrap_or(0))
            .div_ceil(8)
            .max(1),
    );
}

fn lagrangian_lb(
    model: &CoverModel,
    lambda: &[f64],
    mu: &[f64],
    rc_buf: &mut [f64],
    frame: &mut clock::ClockFrame<'_>,
) -> f64 {
    compute_reduced_costs(model, lambda, mu, rc_buf, frame);
    let mut z_l = 0.0_f64;
    let mut ops = 0_u64;
    for (i, r) in model.cover_rows.iter().enumerate() {
        let mut neg_sum = 0_i64;
        ops = ops.saturating_add(u64::try_from(r.terms.len().saturating_add(1)).unwrap_or(1));
        for &t in &r.terms {
            if !t.sense_one {
                neg_sum = neg_sum.saturating_add(t.weight);
            }
        }
        let eff_rhs = (r.rhs.saturating_sub(neg_sum)) as f64;
        z_l += lambda.get(i).copied().unwrap_or(0.0) * eff_rhs;
    }
    ops = ops.saturating_add(
        u64::try_from(model.pack_rows.len().saturating_add(rc_buf.len())).unwrap_or(0),
    );
    frame.record(clock::CounterFamily::Scan, ops.div_ceil(8).max(1));
    for (p, pr) in model.pack_rows.iter().enumerate() {
        z_l -= mu.get(p).copied().unwrap_or(0.0) * (pr.cap as f64);
    }
    for &r_c in rc_buf.iter() {
        if r_c < 0.0 {
            z_l += r_c;
        }
    }

    z_l
}

fn run_lagrangian_cover_search(
    model: &CoverModel,
    max_iters: usize,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&clock::CancelToken>,
) -> Vec<CoverSolution> {
    let n_cov = model.cover_cols.len();
    let m_cov = model.cover_rows.len();
    let m_pack = model.pack_rows.len();

    let mut seen = BTreeSet::new();
    let mut pool: Vec<CoverSolution> = Vec::new();
    let mut best_ub: Option<f64> = None;

    let mut record_sol =
        |sol: CoverSolution, pool: &mut Vec<CoverSolution>, ub: &mut Option<f64>| {
            if sol.cover_violations == 0 && sol.pack_violations == 0 {
                *ub = Some(ub.map_or(sol.orig_obj, |b| b.min(sol.orig_obj)));
            }
            if seen.insert(sol.selected.clone()) {
                pool.push(sol);
                pool.sort_by(|a, b| {
                    a.cover_violations
                        .cmp(&b.cover_violations)
                        .then_with(|| a.pack_violations.cmp(&b.pack_violations))
                        .then_with(|| a.orig_obj.total_cmp(&b.orig_obj))
                        .then_with(|| a.selected.cmp(&b.selected))
                });
            }
        };

    let (mut lambda, mut mu) = initialize_multipliers(model);
    let init_mult_ops = model
        .cover_rows
        .iter()
        .map(|r| r.terms.len().max(1))
        .sum::<usize>()
        .saturating_mul(2)
        .saturating_add(model.cover_rows.len().saturating_mul(4));
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(init_mult_ops.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut rc = model.costs.clone();
    let has_dual_guidance = model
        .cover_row_duals
        .iter()
        .chain(&model.pack_row_duals)
        .any(|&d| d > 1e-9);
    let row_weights: Option<Vec<f64>> = has_dual_guidance.then(|| {
        let (sum_d, cnt_d) = model
            .cover_row_duals
            .iter()
            .filter(|&&d| d > 1e-9)
            .fold((0.0_f64, 0_usize), |(s, c), &d| (s + d, c + 1));
        let mean_dual = if cnt_d > 0 {
            (sum_d / (cnt_d as f64)).max(1e-6)
        } else {
            1.0
        };
        model
            .cover_row_duals
            .iter()
            .map(|&d| (1.0 + (d / mean_dual)).clamp(1.0, 16.0))
            .collect()
    });

    let sol0 = run_greedy_and_prune(model, &rc, row_weights.as_deref(), frame, cancel);
    record_sol(sol0, &mut pool, &mut best_ub);

    if has_dual_guidance && !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut lp_rc = vec![0.0_f64; n_cov];
        compute_reduced_costs(
            model,
            &model.cover_row_duals,
            &model.pack_row_duals,
            &mut lp_rc,
            frame,
        );
        let sol_lp = run_greedy_and_prune(model, &lp_rc, row_weights.as_deref(), frame, cancel);
        record_sol(sol_lp, &mut pool, &mut best_ub);

        let z_bc = lagrangian_lb(model, &lambda, &mu, &mut rc, frame);
        let z_lp = lagrangian_lb(
            model,
            &model.cover_row_duals,
            &model.pack_row_duals,
            &mut lp_rc,
            frame,
        );
        if z_lp > z_bc {
            lambda.clone_from(&model.cover_row_duals);
            mu.clone_from(&model.pack_row_duals);
        }
    }

    let cost_scale = model.costs.iter().map(|c| c.abs()).fold(1.0_f64, f64::max);
    let mut best_lb = f64::NEG_INFINITY;
    let mut best_lambda = lambda.clone();
    let mut best_mu = mu.clone();
    let mut step_scale = 1.0_f64;
    let mut no_lb_improve = 0_usize;

    let mut cov_grad = vec![0.0_f64; m_cov];
    let mut pack_grad = vec![0.0_f64; m_pack];
    let mut last_greedy_sub = frame.elapsed_sub_ticks();
    let mut greedy_cooldown_sub = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack))
            .unwrap_or(1)
            .saturating_mul(2)
            .max(16),
    );

    for step in 0..max_iters.max(1) {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        compute_reduced_costs(model, &lambda, &mu, &mut rc, frame);

        let mut z_l = 0.0_f64;
        for (i, r) in model.cover_rows.iter().enumerate() {
            let mut neg_sum = 0_i64;
            for &t in &r.terms {
                if !t.sense_one {
                    neg_sum = neg_sum.saturating_add(t.weight);
                }
            }
            let eff_rhs = (r.rhs.saturating_sub(neg_sum)) as f64;
            z_l += lambda.get(i).copied().unwrap_or(0.0) * eff_rhs;
            if let Some(slot) = cov_grad.get_mut(i) {
                *slot = eff_rhs;
            }
        }
        for (p, pr) in model.pack_rows.iter().enumerate() {
            let cap_f = pr.cap as f64;
            z_l -= mu.get(p).copied().unwrap_or(0.0) * cap_f;
            if let Some(slot) = pack_grad.get_mut(p) {
                *slot = -cap_f;
            }
        }
        for (col, &r_c) in rc.iter().enumerate() {
            if r_c < 0.0 {
                z_l += r_c;
                if let Some(c_adj) = model.col_cover_rows.get(col) {
                    for &occ in c_adj {
                        if let Some(g) = cov_grad.get_mut(occ.row) {
                            if occ.sense_one {
                                *g -= occ.weight as f64;
                            } else {
                                *g += occ.weight as f64;
                            }
                        }
                    }
                }
                if let Some(p_adj) = model.col_pack_rows.get(col) {
                    for &(p_idx, weight) in p_adj {
                        if let Some(g) = pack_grad.get_mut(p_idx) {
                            *g += weight as f64;
                        }
                    }
                }
            }
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack)).unwrap_or(1),
        );

        let improved_lb = z_l > best_lb + 1e-6 * (1.0 + best_lb.abs());
        if improved_lb {
            best_lb = z_l;
            best_lambda.clone_from(&lambda);
            best_mu.clone_from(&mu);
            no_lb_improve = 0;
        } else {
            no_lb_improve = no_lb_improve.saturating_add(1);
            if no_lb_improve >= 8 {
                step_scale *= 0.5;
                no_lb_improve = 0;
                if step_scale <= 1e-4 {
                    break;
                }
            }
        }

        let greedy_due = step == 0
            || improved_lb
            || frame.elapsed_sub_ticks().saturating_sub(last_greedy_sub) >= greedy_cooldown_sub;
        if greedy_due {
            let t0 = frame.elapsed_sub_ticks();
            let sol = run_greedy_and_prune(model, &rc, row_weights.as_deref(), frame, cancel);
            let greedy_cost = frame.elapsed_sub_ticks().saturating_sub(t0);
            greedy_cooldown_sub = greedy_cost.saturating_mul(2).max(1);
            last_greedy_sub = frame.elapsed_sub_ticks();
            record_sol(sol, &mut pool, &mut best_ub);
        }

        let norm2: f64 = cov_grad
            .iter()
            .zip(&lambda)
            .map(|(&g, &l)| if g < 0.0 && l <= 0.0 { 0.0 } else { g * g })
            .sum::<f64>()
            + pack_grad
                .iter()
                .zip(&mu)
                .map(|(&g, &m)| if g < 0.0 && m <= 0.0 { 0.0 } else { g * g })
                .sum::<f64>();
        if norm2 <= 1e-12 {
            break;
        }
        let target_gap = best_ub
            .map(|ub| (ub - z_l).max(cost_scale.max(1.0)))
            .unwrap_or_else(|| {
                if cost_scale.is_finite() {
                    cost_scale.max(1.0)
                } else {
                    1.0
                }
            });
        let alpha = (step_scale * target_gap / norm2).min(cost_scale * 4.0);
        for (l, &g) in lambda.iter_mut().zip(&cov_grad) {
            *l = (*l + alpha * g).max(0.0);
        }
        for (m, &g) in mu.iter_mut().zip(&pack_grad) {
            *m = (*m + alpha * g).max(0.0);
        }
    }

    let pert_wu = u64::try_from(n_cov.saturating_add(m_cov).saturating_add(m_pack))
        .unwrap_or(1)
        .saturating_mul(64)
        .max(256);
    let pert_budget_sub = clock::DetClock::work_units_to_sub_ticks(pert_wu);
    let mut pert_frame = frame.push_frame_sub_ticks(pert_budget_sub);
    let mut pert_rc = vec![0.0_f64; n_cov];
    for _ in 0..max_iters.max(1) {
        if pert_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let prev_len = pool.len();
        compute_reduced_costs(model, &best_lambda, &best_mu, &mut pert_rc, &mut pert_frame);
        for slot in &mut pert_rc {
            let jit = 0.9 + 0.2 * rng.next_f64();
            *slot *= jit;
        }
        pert_frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(n_cov.div_ceil(8).max(1)).unwrap_or(1),
        );
        let sol = run_greedy_and_prune(
            model,
            &pert_rc,
            row_weights.as_deref(),
            &mut pert_frame,
            cancel,
        );
        record_sol(sol, &mut pool, &mut best_ub);
        if pool.len() == prev_len && best_ub.is_some() {
            break;
        }
    }
    let _ = pert_frame.finish();

    pool
}

struct FinalizeCoverContext<'a> {
    km: &'a model::Model,
    shared_model: Option<&'a Arc<model::Model>>,
    st: &'a structure::Structure,
    cover: &'a CoverModel,
    obj_coeffs: &'a [i64],
    relaxed: &'a [f64],
    has_relaxation: bool,
    local_boxes: Option<&'a [trail::ColBox]>,
    lp_policy: &'a policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    cancel: Option<&'a clock::CancelToken>,
}

fn finalize_cover_solution(
    ctx: &FinalizeCoverContext<'_>,
    selected: &[bool],
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let km = ctx.km;
    let st = ctx.st;
    let cover = ctx.cover;
    let ncols = km.num_cols();
    let cols = km.columns();
    let mut full_vals = vec![0_i64; ncols];
    let mut has_non_cover_int = false;

    for (c, spec) in cols.iter().enumerate() {
        let cbox = ctx
            .local_boxes
            .and_then(|lb| lb.get(c))
            .copied()
            .unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
        let fixed =
            matches!((cbox.lower.finite(), cbox.upper.finite()), (Some(l), Some(h)) if l == h);
        if fixed {
            if let Some(t) = full_vals.get_mut(c) {
                *t = cbox.lower.finite().unwrap_or(0);
            }
            continue;
        }
        if let Some(Some(local)) = cover.col_to_local.get(c).copied() {
            let bit = i64::from(selected.get(local).copied().unwrap_or(false));
            if let Some(t) = full_vals.get_mut(c) {
                *t = verify::clamp_i64_to_box(cbox.lower, cbox.upper, bit);
            }
            continue;
        }
        if spec.integrality == problem::column::Integrality::Integer {
            has_non_cover_int = true;
            let seed = if ctx.has_relaxation {
                let rx = ctx.relaxed.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            } else {
                verify::initial_integer_seed_in_box(
                    &cbox,
                    ctx.obj_coeffs.get(c).copied().unwrap_or(0),
                    st.locks.get(spec.id),
                )
            };
            if let Some(t) = full_vals.get_mut(c) {
                *t = seed;
            }
        } else if let Some(t) = full_vals.get_mut(c) {
            *t = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
        }
    }

    if has_non_cover_int || !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
        let Some(base_trail) = verify::trail_from_model_and_boxes(km, ctx.local_boxes) else {
            return Ok(verify::RuleOutcome::None);
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, ctx.local_boxes),
        );
        let mut sweep_boxes: Option<Vec<trail::ColBox>> = None;
        if has_non_cover_int {
            if !verify::setup_fits_frame(clock, verify::propagator_setup_ops(km, ctx.shared_model))
            {
                return Ok(verify::RuleOutcome::None);
            }
            let km_arc = verify::shared_or_cloned_model(km, ctx.shared_model, clock);
            let mut prop = propagation::Propagation::new(km_arc);
            clock.record(clock::CounterFamily::Scan, prop.setup_ops());
            let mut t_trail = base_trail.clone();
            let mut conflict = false;
            for (local, &orig) in cover.cover_cols.iter().enumerate() {
                let Some(spec) = cols.get(orig) else {
                    continue;
                };
                let bit = i64::from(selected.get(local).copied().unwrap_or(false));
                if t_trail.push_decision(trail::Literal::lower(spec.id, bit))
                    == Ok(trail::TightenOutcome::Conflict)
                    || t_trail.propagate(
                        trail::Literal::upper(spec.id, bit),
                        trail::TrailReason::Decision,
                    ) == Ok(trail::TightenOutcome::Conflict)
                {
                    conflict = true;
                    break;
                }
            }
            if !conflict {
                let level_id = km
                    .levels()
                    .get(ctx.target.active_slot)
                    .map_or(problem::objective::LevelId::new(0), |l| l.id);
                let prop_cap = verify::initial_propagation_cap_sub_ticks(clock, km);
                let mut pframe = clock.push_frame_sub_ticks(prop_cap);
                let prop_out = prop.propagate(&mut t_trail, st, level_id, None, pframe.clock_mut());
                let _ = pframe.finish();
                if !matches!(prop_out, propagation::PropagateOutcome::Conflict { .. }) {
                    for (c, spec) in cols.iter().enumerate() {
                        if spec.integrality == problem::column::Integrality::Integer
                            && let Some(bx) = t_trail.box_of(spec.id)
                            && let Some(t) = full_vals.get_mut(c)
                        {
                            *t = verify::clamp_i64_to_box(bx.lower, bx.upper, *t);
                        }
                    }
                    sweep_boxes = Some(t_trail.boxes().to_vec());
                } else if verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
                    return Ok(verify::RuleOutcome::None);
                }
            }
        }
        if !verify::pure_integer_rows_satisfied(km, &full_vals, clock) {
            let boxes = sweep_boxes.as_deref().unwrap_or_else(|| base_trail.boxes());
            let nnz_wu = u64::try_from(km.total_nnz().max(1))
                .unwrap_or(u64::MAX)
                .saturating_mul(4)
                .max(4_096);
            let sweep_cap = clock::DetClock::work_units_to_sub_ticks(nnz_wu);
            let mut sframe = clock.push_frame_sub_ticks(sweep_cap);
            if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                km,
                &full_vals,
                &mut sframe,
            ) {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    boxes,
                    &mut full_vals,
                    &mut inc,
                    ctx.obj_coeffs,
                    1,
                    &mut sframe,
                );
            }
            let _ = sframe.finish();
        }
    }

    verify::complete_or_defer_i64(km, &full_vals, ctx.lp_policy, ctx.target, ctx.cancel, clock)
}

/// Runs the Balas-Carrera Lagrangian set-covering/partitioning heuristic
/// strictly inside `clock`'s active frame budget.
pub fn run_set_cover(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: SetCoverConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = SetCoverSuiteOpts {
        cfg,
        shared_model: None,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
        row_duals: None,
    };
    match run_set_cover_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_set_cover_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: SetCoverSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        heur::ledger::RuleFamily::SetCover.slot(),
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::RuleOutcome::None);
    }

    let cover = {
        let mut setup_frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let extracted = CoverModel::extract(
            km,
            st,
            opts.local_boxes,
            opts.active_slot,
            opts.row_duals,
            &mut setup_frame,
            cancel,
        );
        let _ = setup_frame.finish();
        let Some(c) = extracted else {
            return Ok(verify::RuleOutcome::None);
        };
        c
    };

    if cover.cover_rows.len() < opts.cfg.min_cover_rows.max(1) {
        return Ok(verify::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(u64::try_from(ncols).unwrap_or(u64::MAX))
            .div_ceil(8)
            .max(1),
    );
    let mut rng = clock::DeterministicRng::new(
        0x5E7C_07E2_u64 ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        clock.worker(),
    );

    let solutions = {
        let mut search_frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let sols = run_lagrangian_cover_search(
            &cover,
            #[allow(deprecated)]
            opts.cfg.max_subgradient_iters,
            &mut rng,
            &mut search_frame,
            cancel,
        );
        let _ = search_frame.finish();
        sols
    };

    let fctx = FinalizeCoverContext {
        km,
        shared_model: opts.shared_model,
        st,
        cover: &cover,
        obj_coeffs: &obj_coeffs,
        relaxed: &relaxed,
        has_relaxation: relaxation.is_some(),
        local_boxes: opts.local_boxes,
        lp_policy,
        target,
        cancel,
    };
    finalize_ranked_solutions(&fctx, solutions, opts.active_slot, cancel, clock)
}

fn finalize_ranked_solutions(
    fctx: &FinalizeCoverContext<'_>,
    solutions: Vec<CoverSolution>,
    active_slot: usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    for sol in solutions {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        match finalize_cover_solution(fctx, &sol.selected, clock)? {
            verify::RuleOutcome::Candidate(cand) => {
                let better = best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    best = Some(cand);
                }
            }
            verify::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::push_unique_skeleton(&mut skeletons, skel, clock);
                }
            }
            verify::RuleOutcome::None => {}
        }
    }

    if let Some(cand) = best {
        return Ok(verify::RuleOutcome::Candidate(cand));
    }
    if !skeletons.is_empty() {
        verify::rank_skeletons_by_int_obj(fctx.km, active_slot, &mut skeletons, clock);
        return Ok(verify::RuleOutcome::PendingSkeletons(skeletons));
    }

    Ok(verify::RuleOutcome::None)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_exact::number;

    use crate::kernel::{model, structure};
    use crate::policy;

    #[test]
    fn set_cover_solves_weighted_set_covering_instance() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        let sets: &[&[usize]] = &[&[0, 1, 2], &[1, 3, 4], &[2, 4, 5], &[0, 3, 5]];
        for (idx, members) in sets.iter().enumerate() {
            let terms: Vec<_> = members
                .iter()
                .filter_map(|&m| vars.get(m).map(|&col| (col, 1_i64)))
                .collect();
            b.add_linear(
                terms,
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(idx).unwrap_or(0),
                )),
            )
            .expect("cover row");
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_set_cover(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn set_cover_projects_capacitated_vub_facility_network_and_completes_flows() {
        // Facility / network design model: 3 binary switches y_0..y_2, 6 continuous flows
        // x_{f, d} >= 0 serving 2 demands (d0 >= 5, d1 >= 4) through single-binary capacity
        // rows x_{f, d0} + x_{f, d1} <= 6 * y_f (no 2-var VUBs).
        let mut b = problem::builder::Builder::new();
        let y: Vec<_> = (0..3).map(|_| b.add_binary().expect("y")).collect();
        let x0: Vec<_> = (0..3)
            .map(|_| b.add_continuous(0_i64, 10_i64).expect("x0"))
            .collect();
        let x1: Vec<_> = (0..3)
            .map(|_| b.add_continuous(0_i64, 10_i64).expect("x1"))
            .collect();

        // Demand rows: sum_f x0[f] >= 5, sum_f x1[f] >= 4.
        b.add_linear(
            x0.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("d0");
        b.add_linear(
            x1.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("d1");
        // Single-binary capacity rows: x0[f] + x1[f] - 6 * y[f] <= 0.
        for f in 0..3 {
            if let (Some(&xf0), Some(&xf1), Some(&yf)) = (x0.get(f), x1.get(f), y.get(f)) {
                b.add_linear(
                    [(xf0, 1_i64), (xf1, 1_i64), (yf, -6_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(f + 2).unwrap_or(2),
                    )),
                )
                .expect("cap");
            }
        }
        let mut obj = Vec::new();
        for (f, &yf) in y.iter().enumerate() {
            obj.push((yf, i64::try_from((f + 1) * 10).unwrap_or(10)));
        }
        for &xf in x0.iter().chain(x1.iter()) {
            obj.push((xf, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = super::run_set_cover(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("SetCover must solve capacitated single-binary facility network");
        let _ = frame.finish();
        // Cheapest valid choice opens y[0] and y[1] (cost 10 + 20 = 30) plus 9 units of flow (9) = 39.
        assert_eq!(cand.objective, number::Rational::from(39_i64));
    }

    #[test]
    fn set_cover_one_drop_pruning_resolves_set_partitioning_and_redundant_columns() {
        // Set-partitioning instance: rows 0..3 require == 1, row 4 requires >= 1.
        // Expensive hub column x4 covers multiple rows, while cheap columns x0..x3 partition
        // cleanly without violating equality rows.
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..5).map(|_| b.add_binary().expect("x")).collect();
        let (x0, x1, x2, x3, x4) = (
            x.first().copied().expect("x0"),
            x.get(1).copied().expect("x1"),
            x.get(2).copied().expect("x2"),
            x.get(3).copied().expect("x3"),
            x.get(4).copied().expect("x4"),
        );
        b.add_linear(
            [(x0, 1_i64), (x4, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("p0");
        b.add_linear(
            [(x1, 1_i64), (x4, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("p1");
        b.add_linear(
            [(x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("p2");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 2_i64),
                (x1, 3_i64),
                (x2, 4_i64),
                (x3, 100_i64),
                (x4, 50_i64),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = super::run_set_cover(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("SetCover must solve set-partitioning instance");
        let _ = frame.finish();
        // Optimal partition: x0=1, x1=1, x2=1 => 2 + 3 + 4 = 9.
        assert_eq!(cand.objective, number::Rational::from(9_i64));
    }

    #[test]
    fn set_cover_uses_lp_row_duals_to_guide_selection_weights() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 6_i64), (x2, 5_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let duals = [4.0_f64, 4.0_f64];
        let out = super::run_set_cover_in_suite(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverSuiteOpts {
                cfg: super::SetCoverConfig::default(),
                shared_model: None,
                local_boxes: None,
                defer_completion: false,
                active_slot: 0,
                row_duals: Some(&duals),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        let crate::heur::verify::RuleOutcome::Candidate(cand) = out else {
            panic!("expected Candidate from dual-guided set cover, got {out:?}");
        };
        assert_eq!(cand.objective, number::Rational::from(6_i64));
    }

    #[test]
    fn set_cover_solves_binary_vub_facility_cardinality_with_epigraph() {
        // 4 facilities u[0..4] with sum u <= 2, 4 clients assigned via x[c, f],
        // VUB x[c, f] - u[f] <= 0, and continuous epigraph z >= sum_f cost * x[c, f].
        // u[2], u[3] have cheaper facility/assignment costs on client 0..1, tempting greedy
        // to open u[0]..u[1] first (hitting sum u <= 2) or mix closed u[f] without VUB awareness.
        let mut b = problem::builder::Builder::new();
        let u: Vec<_> = (0..4).map(|_| b.add_binary().expect("u")).collect();
        let mut x = Vec::new();
        for _c in 0..4 {
            let row: Vec<_> = (0..4).map(|_| b.add_binary().expect("x")).collect();
            x.push(row);
        }
        let z = b.add_continuous(0_i64, 1_000_i64).expect("z");
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            u.iter().map(|&col| (col, 1_i64)),
            problem::scalar::LinearRange::le(2_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("card");
        for (c_idx, row) in x.iter().enumerate() {
            b.add_linear(
                row.iter().map(|&col| (col, 1_i64)),
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("assign");
            for (f_idx, &xcf) in row.iter().enumerate() {
                if let Some(&uf) = u.get(f_idx) {
                    b.add_linear(
                        [(xcf, 1_i64), (uf, -1_i64)],
                        problem::scalar::LinearRange::le(0_i64),
                        problem::constraint::Origin::Model(tag),
                    )
                    .expect("vub");
                }
            }
            let mut epi: Vec<_> = row
                .iter()
                .enumerate()
                .map(|(f_idx, &xcf)| {
                    let cost = i64::try_from((c_idx + 1) * (f_idx + 1)).unwrap_or(1);
                    (xcf, -cost)
                })
                .collect();
            epi.push((z, 1_i64));
            b.add_linear(
                epi,
                problem::scalar::LinearRange::ge(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epigraph");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = super::run_set_cover(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("SetCover must solve binary VUB facility cardinality with epigraph");
        let _ = frame.finish();
        assert!(cand.objective >= number::Rational::from(1_i64));
    }

    #[test]
    fn finalize_ranked_solutions_scales_across_one_to_four_without_repair_limit_cliff() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let tag = problem::constraint::Tag::new(0);
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("cover");
        b.add_linear(
            [(x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("choose_23");
        b.add_linear(
            [(x0, 1_i64), (x1, -1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("tie_01");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("both_01");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (x2, 10_i64), (x3, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let st = structure::Structure::extract_from_model(&km, frame.clock_mut());
        let cover = super::CoverModel::extract(&km, &st, None, 0, None, &mut frame, None)
            .expect("cover model extracted");
        let obj_coeffs = crate::heur::verify::objective_coeffs_i64_at(&km, 0);
        let relaxed = crate::heur::verify::relaxation_values(&km, None);
        let lp_pol = policy::LpBridgePolicy::default();
        let fctx = super::FinalizeCoverContext {
            km: &km,
            shared_model: None,
            st: &st,
            cover: &cover,
            obj_coeffs: &obj_coeffs,
            relaxed: &relaxed,
            has_relaxation: false,
            local_boxes: None,
            lp_policy: &lp_pol,
            target: crate::heur::verify::CompletionTarget::new(
                crate::heur::CandidateSource::Rounding,
                crate::heur::ledger::RuleFamily::SetCover.slot(),
                false,
                0,
            ),
            cancel: None,
        };

        let make_selected = |bits: [bool; 4]| -> Vec<bool> {
            let mut sel = vec![false; cover.cover_cols.len()];
            for (orig, bit) in bits.into_iter().enumerate() {
                if let Some(Some(local)) = cover.col_to_local.get(orig).copied()
                    && let Some(slot) = sel.get_mut(local)
                {
                    *slot = bit;
                }
            }
            sel
        };
        let ranked = [
            super::CoverSolution {
                selected: make_selected([false, false, true, false]),
                cover_violations: 1,
                pack_violations: 0,
                orig_obj: 10.0,
            },
            super::CoverSolution {
                selected: make_selected([false, false, false, true]),
                cover_violations: 1,
                pack_violations: 0,
                orig_obj: 2.0,
            },
            super::CoverSolution {
                selected: make_selected([true, true, true, false]),
                cover_violations: 1,
                pack_violations: 0,
                orig_obj: 12.0,
            },
            super::CoverSolution {
                selected: make_selected([true, true, false, true]),
                cover_violations: 1,
                pack_violations: 0,
                orig_obj: 4.0,
            },
        ];

        for k in 1..=4_usize {
            let prefix = ranked.get(..k).unwrap_or(&[]).to_vec();
            let out = super::finalize_ranked_solutions(&fctx, prefix, 0, None, frame.clock_mut())
                .expect("finalize ok");
            match k {
                1 | 2 => assert!(
                    matches!(out, crate::heur::verify::RuleOutcome::None),
                    "first two non-repairable solutions should yield None at k={k}"
                ),
                3 => {
                    let crate::heur::verify::RuleOutcome::Candidate(cand) = out else {
                        panic!("k=3 must reach 3rd ranked solution without repair_limit=2 cliff");
                    };
                    assert_eq!(cand.objective, number::Rational::from(12_i64));
                }
                4 => {
                    let crate::heur::verify::RuleOutcome::Candidate(cand) = out else {
                        panic!("k=4 must reach 4th ranked solution and pick better objective");
                    };
                    assert_eq!(cand.objective, number::Rational::from(4_i64));
                }
                _ => {}
            }
        }
        let _ = frame.finish();
    }
}
