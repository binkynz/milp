//! Three-row complementarity MIR triplet aggregation over shared fractional binaries.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::space::validity;

use super::seed;
use crate::env as separate;

const FRAC_BIN_TOL: f64 = 1e-5;

struct TripletPartnerPair<'a> {
    seed: &'a separate::BaseInequality,
    v1: column::Id,
    c1: i128,
    v2: column::Id,
    c2: i128,
    b1: &'a separate::BaseInequality,
    p1: i128,
    q1: i128,
    joined_01: Option<validity::Validity>,
    b2: &'a separate::BaseInequality,
}

pub(super) fn collect_triplet_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
    seeds: &[(bool, f64, usize, usize, usize)],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut bin_cache: Vec<Option<Vec<column::Id>>> = vec![None; bases.len()];
    let mut ranked_buf: Vec<(bool, f64, u128, column::Id, i128)> = Vec::new();
    let mut targets: Vec<(column::Id, i128)> = Vec::new();
    let mut merge_buf: Vec<(column::Id, i128)> = Vec::new();
    let mut scored_results: Vec<(f64, usize, usize, usize, separate::BaseInequality)> = Vec::new();
    let total_seeds = seeds.len();

    for (seed_pos, &(_, _, _, _, seed_idx)) in seeds.iter().enumerate() {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(seed_base) = bases.get(seed_idx) else {
            continue;
        };
        let rem_seeds = u64::try_from(total_seeds.saturating_sub(seed_pos))
            .unwrap_or(1)
            .max(1);
        let seed_share = env.control.budget.saturating_sub(*work).div_ceil(rem_seeds);
        let seed_deadline = (*work).saturating_add(seed_share).min(env.control.budget);
        *work = work.saturating_add(
            u64::try_from(seed_base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        fill_triplet_targets(env, seed_base, index, &mut ranked_buf, &mut targets);
        if targets.len() < 2 || *work >= seed_deadline {
            continue;
        }
        ensure_bin_cache(&mut bin_cache, seed_idx, env, seed_base, work);

        let total_pairs = targets
            .len()
            .saturating_mul(targets.len().saturating_sub(1))
            / 2;
        let mut pair_pos = 0_usize;
        let mut best_for_seed: Option<(f64, usize, usize, separate::BaseInequality)> = None;
        for i in 0..targets.len() {
            if *work >= seed_deadline || env.is_cancelled() {
                break;
            }
            let Some(&(v1, c1)) = targets.get(i) else {
                continue;
            };
            let Some(b1_bucket) = index.get(&v1) else {
                pair_pos = pair_pos.saturating_add(targets.len().saturating_sub(i + 1));
                continue;
            };
            let partners_1 = if c1 >= 0 {
                &b1_bucket.neg
            } else {
                &b1_bucket.pos
            };
            for j in (i + 1)..targets.len() {
                if *work >= seed_deadline || env.is_cancelled() {
                    break;
                }
                let rem_pairs = u64::try_from(total_pairs.saturating_sub(pair_pos))
                    .unwrap_or(1)
                    .max(1);
                pair_pos = pair_pos.saturating_add(1);
                let pair_share = seed_deadline.saturating_sub(*work).div_ceil(rem_pairs);
                let pair_deadline = (*work).saturating_add(pair_share).min(seed_deadline);
                let Some(&(v2, c2)) = targets.get(j) else {
                    continue;
                };
                let Some(b2_bucket) = index.get(&v2) else {
                    continue;
                };
                let partners_2 = if c2 >= 0 {
                    &b2_bucket.neg
                } else {
                    &b2_bucket.pos
                };
                let total_p1 = partners_1.len();
                for (p1_pos, p1_ent) in partners_1.iter().enumerate() {
                    if *work >= pair_deadline || env.is_cancelled() {
                        break;
                    }
                    let rem_p1 = u64::try_from(total_p1.saturating_sub(p1_pos))
                        .unwrap_or(1)
                        .max(1);
                    let p1_share = pair_deadline.saturating_sub(*work).div_ceil(rem_p1);
                    let p1_deadline = (*work).saturating_add(p1_share).min(pair_deadline);
                    if p1_ent.base_idx == seed_idx {
                        *work = work.saturating_add(1);
                        continue;
                    }
                    let Some(b1) = bases.get(p1_ent.base_idx) else {
                        *work = work.saturating_add(1);
                        continue;
                    };
                    ensure_bin_cache(&mut bin_cache, p1_ent.base_idx, env, b1, work);
                    let (seed_bins_len, bins_1_len, ab_common) = {
                        let s_bins = cached_bins(&bin_cache, seed_idx);
                        let b1_bins = cached_bins(&bin_cache, p1_ent.base_idx);
                        (s_bins.len(), b1_bins.len(), has_common_col(s_bins, b1_bins))
                    };
                    let share_work = u64::try_from(seed_bins_len.saturating_add(bins_1_len))
                        .unwrap_or(1)
                        .div_ceil(8)
                        .max(1);
                    let (p1, q1) = super::pair_coeffs(&b1.derivation, v1, v2);
                    let joined_01 =
                        separate::join_validity(seed_base.validity, b1.validity, env.scope.lineage);

                    for p2_ent in partners_2 {
                        if *work >= p1_deadline || env.is_cancelled() {
                            break;
                        }
                        if p2_ent.base_idx == seed_idx || p2_ent.base_idx == p1_ent.base_idx {
                            *work = work.saturating_add(1);
                            continue;
                        }
                        let Some(b2) = bases.get(p2_ent.base_idx) else {
                            *work = work.saturating_add(1);
                            continue;
                        };
                        ensure_bin_cache(&mut bin_cache, p2_ent.base_idx, env, b2, work);
                        *work = work.saturating_add(share_work);
                        if !ab_common {
                            let s_bins = cached_bins(&bin_cache, seed_idx);
                            let b1_bins = cached_bins(&bin_cache, p1_ent.base_idx);
                            let b2_bins = cached_bins(&bin_cache, p2_ent.base_idx);
                            if !has_common_col(s_bins, b2_bins) && !has_common_col(b1_bins, b2_bins)
                            {
                                continue;
                            }
                        }

                        let ctx = TripletPartnerPair {
                            seed: seed_base,
                            v1,
                            c1,
                            v2,
                            c2,
                            b1,
                            p1,
                            q1,
                            joined_01,
                            b2,
                        };
                        if let Some((eff_sq, bad_after, cand_base)) =
                            evaluate_triplet(env, bases, &ctx, &mut merge_buf, work, p1_deadline)
                            && eff_sq > 0.0
                        {
                            let len = cand_base.derivation.len();
                            let replace =
                                best_for_seed
                                    .as_ref()
                                    .is_none_or(|&(b_eff, b_bad, b_len, _)| {
                                        eff_sq.total_cmp(&b_eff) == Ordering::Greater
                                            || (eff_sq.total_cmp(&b_eff) == Ordering::Equal
                                                && (bad_after < b_bad
                                                    || (bad_after == b_bad && len < b_len)))
                                    });
                            if replace {
                                best_for_seed = Some((eff_sq, bad_after, len, cand_base));
                            }
                        }
                    }
                }
            }
        }

        if let Some((eff_sq, bad_after, len, cand)) = best_for_seed {
            scored_results.push((eff_sq, bad_after, len, seed_idx, cand));
        }
    }

    scored_results.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
    });
    scored_results
        .into_iter()
        .map(|(_, _, _, _, b)| b)
        .collect()
}

#[inline]
fn cached_bins(cache: &[Option<Vec<column::Id>>], idx: usize) -> &[column::Id] {
    cache.get(idx).and_then(Option::as_deref).unwrap_or(&[])
}

fn ensure_bin_cache(
    cache: &mut [Option<Vec<column::Id>>],
    idx: usize,
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    work: &mut u64,
) {
    if let Some(slot) = cache.get_mut(idx)
        && slot.is_none()
    {
        *work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        *slot = Some(fractional_binary_cols(env, base));
    }
}

fn fill_triplet_targets(
    env: &separate::SeparationEnv<'_>,
    seed_base: &separate::BaseInequality,
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
    ranked: &mut Vec<(bool, f64, u128, column::Id, i128)>,
    out: &mut Vec<(column::Id, i128)>,
) {
    ranked.clear();
    out.clear();
    for (col, coeff) in seed_base.derivation.terms() {
        if !env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
        {
            continue;
        }
        let Some(bucket) = index.get(&col) else {
            continue;
        };
        let partners = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
        if partners.is_empty() {
            continue;
        }
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let (is_unbounded, score) =
            seed::continuous_penalty(env, col, coeff, val).unwrap_or((false, 0.0));
        ranked.push((is_unbounded, score, coeff.unsigned_abs(), col, coeff));
    }
    ranked.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| r.1.total_cmp(&l.1))
            .then_with(|| r.2.cmp(&l.2))
            .then_with(|| l.3.cmp(&r.3))
    });
    out.reserve(ranked.len());
    for &(_, _, _, col, coeff) in ranked.iter() {
        out.push((col, coeff));
    }
}

fn fractional_binary_cols(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Vec<column::Id> {
    let mut out = Vec::new();
    for (col, _) in base.derivation.terms() {
        if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            if val > FRAC_BIN_TOL && val < 1.0 - FRAC_BIN_TOL {
                out.push(col);
            }
        }
    }
    out
}

fn has_common_col(left: &[column::Id], right: &[column::Id]) -> bool {
    let mut i = 0_usize;
    let mut j = 0_usize;
    while let (Some(&l), Some(&r)) = (left.get(i), right.get(j)) {
        match l.cmp(&r) {
            Ordering::Less => i = i.saturating_add(1),
            Ordering::Greater => j = j.saturating_add(1),
            Ordering::Equal => return true,
        }
    }

    false
}

fn evaluate_triplet(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    ctx: &TripletPartnerPair<'_>,
    merge_buf: &mut Vec<(column::Id, i128)>,
    work: &mut u64,
    budget: u64,
) -> Option<(f64, usize, separate::BaseInequality)> {
    *work = work.saturating_add(1);
    let (p2, q2) = super::pair_coeffs(&ctx.b2.derivation, ctx.v2, ctx.v1);
    let (wb, w1, w2) = super::solve_two_row_weights(ctx.c1, ctx.c2, ctx.p1, ctx.q1, p2, q2)?;

    let joined_01 = ctx.joined_01?;
    let joined_val = separate::join_validity(joined_01, ctx.b2.validity, env.scope.lineage)?;

    let combine_scan = ctx
        .seed
        .derivation
        .len()
        .saturating_add(ctx.b1.derivation.len())
        .saturating_add(ctx.b2.derivation.len());
    *work = work.saturating_add(u64::try_from(combine_scan).unwrap_or(1).div_ceil(8).max(1));
    let combined_deriv = super::combine_three_derivations(
        &ctx.seed.derivation,
        &ctx.b1.derivation,
        &ctx.b2.derivation,
        (wb, w1, w2),
        (ctx.v1, ctx.v2),
        merge_buf,
    )?;

    *work = work.saturating_add(u64::try_from(combined_deriv.len()).unwrap_or(1));
    let mut rows = Vec::with_capacity(ctx.seed.rows.len() + ctx.b1.rows.len() + ctx.b2.rows.len());
    for &(rp, w) in &ctx.seed.rows {
        rows.push((rp, w.checked_mul(wb)?));
    }
    for &(rp, w) in &ctx.b1.rows {
        rows.push((rp, w.checked_mul(w1)?));
    }
    for &(rp, w) in &ctx.b2.rows {
        rows.push((rp, w.checked_mul(w2)?));
    }

    let cand_base = separate::BaseInequality {
        derivation: combined_deriv,
        rows,
        validity: joined_val,
    };
    let (eff_sq, bad_after) =
        super::score_aggregated_candidate(env, bases, &cand_base, work, budget);

    Some((eff_sq, bad_after, cand_base))
}
