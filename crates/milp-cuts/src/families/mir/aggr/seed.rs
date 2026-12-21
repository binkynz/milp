//! Seed row continuous-variable elimination and penalty scoring for MIR aggregation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_exact::integer;

use crate::env as separate;

pub(super) fn aggregate_seed(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
    work: &mut u64,
    seed_deadline: u64,
) -> Option<separate::BaseInequality> {
    let mut current = seed.clone();
    let mut used = Vec::new();
    let mut best_overall: Option<(f64, separate::BaseInequality)> = None;

    for _step in 0..super::AGGR_CHAIN_DEPTH {
        if *work >= seed_deadline || env.is_cancelled() {
            break;
        }
        *work = work.saturating_add(
            u64::try_from(current.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        let mut targets: Vec<(bool, f64, column::Id, i128)> = Vec::new();
        for (col, coeff) in current.derivation.terms() {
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
            if let Some((is_unbounded, score)) = continuous_penalty(env, col, coeff, val) {
                targets.push((is_unbounded, score, col, coeff));
            }
        }
        targets.sort_by(|l, r| {
            r.0.cmp(&l.0)
                .then_with(|| r.1.total_cmp(&l.1))
                .then_with(|| r.3.abs().cmp(&l.3.abs()))
                .then_with(|| l.2.cmp(&r.2))
        });

        let total_targets = targets.len();
        let mut best_step: Option<(f64, usize, usize, usize, separate::BaseInequality)> = None;
        for (t_pos, (_, _, col, coeff)) in targets.into_iter().enumerate() {
            if *work >= seed_deadline || env.is_cancelled() {
                break;
            }
            let rem_targets = u64::try_from(total_targets.saturating_sub(t_pos))
                .unwrap_or(1)
                .max(1);
            let target_share = seed_deadline.saturating_sub(*work).div_ceil(rem_targets);
            let target_deadline = (*work).saturating_add(target_share).min(seed_deadline);
            let Some(bucket) = index.get(&col) else {
                continue;
            };
            let candidates = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
            for partner in candidates {
                if *work >= target_deadline || env.is_cancelled() {
                    break;
                }
                *work = work.saturating_add(1);
                if used.contains(&partner.base_idx) {
                    continue;
                }
                let Some(partner_base) = bases.get(partner.base_idx) else {
                    continue;
                };
                let g = integer::gcd_u128(coeff.unsigned_abs(), partner.coeff.unsigned_abs());
                let Ok(g_i128) = i128::try_from(g) else {
                    continue;
                };
                if g_i128 <= 0 {
                    continue;
                }
                let f_cur = partner.coeff.abs() / g_i128;
                let f_part = coeff.abs() / g_i128;
                if f_cur <= 0 || f_part <= 0 {
                    continue;
                }
                let Some(scaled_cur) = current.derivation.scale(f_cur) else {
                    continue;
                };
                let Some(next_deriv) = scaled_cur.plus(&partner_base.derivation, f_part) else {
                    continue;
                };
                if next_deriv.is_empty() {
                    continue;
                }
                let Some(joined_val) = separate::join_validity(
                    current.validity,
                    partner_base.validity,
                    env.scope.lineage,
                ) else {
                    continue;
                };
                *work = work.saturating_add(u64::try_from(next_deriv.len()).unwrap_or(1));
                let mut next_rows =
                    Vec::with_capacity(current.rows.len() + partner_base.rows.len());
                let mut overflowed = false;
                for &(rp, w) in &current.rows {
                    if let Some(nw) = w.checked_mul(f_cur) {
                        next_rows.push((rp, nw));
                    } else {
                        overflowed = true;
                        break;
                    }
                }
                for &(rp, w) in &partner_base.rows {
                    if let Some(nw) = w.checked_mul(f_part) {
                        next_rows.push((rp, nw));
                    } else {
                        overflowed = true;
                        break;
                    }
                }
                if overflowed {
                    continue;
                }
                let cand_base = separate::BaseInequality {
                    derivation: next_deriv,
                    rows: next_rows,
                    validity: joined_val,
                };
                let (eff_sq, bad_after) = super::score_aggregated_candidate(
                    env,
                    bases,
                    &cand_base,
                    work,
                    target_deadline,
                );
                let cand_len = cand_base.derivation.len();
                let replace = best_step
                    .as_ref()
                    .is_none_or(|&(b_eff, b_bad, b_len, b_idx, _)| {
                        eff_sq.total_cmp(&b_eff) == Ordering::Greater
                            || (eff_sq.total_cmp(&b_eff) == Ordering::Equal
                                && (bad_after < b_bad
                                    || (bad_after == b_bad
                                        && (cand_len < b_len
                                            || (cand_len == b_len && partner.base_idx < b_idx)))))
                    });
                if replace {
                    best_step = Some((eff_sq, bad_after, cand_len, partner.base_idx, cand_base));
                }
            }
        }

        let Some((step_eff, _, _, partner_idx, next)) = best_step else {
            break;
        };
        used.push(partner_idx);
        if step_eff > 0.0
            && best_overall
                .as_ref()
                .is_none_or(|&(b_eff, _)| step_eff > b_eff)
        {
            best_overall = Some((step_eff, next.clone()));
        }
        current = next;
    }

    best_overall.map(|(_, best)| best)
}

pub(super) fn continuous_penalty(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    val: f64,
) -> Option<(bool, f64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (lo, hi) = (sides.exact_lower(), sides.exact_upper());
    let has_vub =
        crate::vub::vub_of_col(env.vubs(), col, env.scope.level, env.scope.lineage).is_some();
    if lo.is_none() && hi.is_none() && !has_vub {
        return Some((true, 100.0 + (coeff.abs() as f64)));
    }
    let dist_lo = lo.map_or(f64::INFINITY, |l| (val - (l as f64)).max(0.0));
    let dist_hi = hi.map_or(f64::INFINITY, |u| ((u as f64) - val).max(0.0));
    let min_dist = dist_lo.min(dist_hi);

    (min_dist > super::BOUND_DIST_EPS).then_some((false, min_dist))
}
