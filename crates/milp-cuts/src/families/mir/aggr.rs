//! LP-guided multi-row continuous variable elimination and 3-row complementarity MIR
//! aggregation.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_exact::integer;

use crate::{env as separate, exact, families::mir};

// Mathematical aggregation chain depth (up to 2 partner elimination steps).

pub(crate) mod chain;
mod seed;
mod telescope;

pub(super) const AGGR_CHAIN_DEPTH: usize = 2;
const MAX_TRIPLET_WEIGHT: i128 = 1_000_000_000;
const MIN_TRIPLET_MULT: f64 = 1e-6;
const MAX_TRIPLET_MULT: f64 = 1e6;
const FRAC_BIN_TOL: f64 = 1e-5;
pub(super) const TIGHT_SLACK: f64 = 1e-4;
pub(super) const BOUND_DIST_EPS: f64 = 0.05;
pub(super) const BOUND_VIOL_TOL: f64 = 1e-5;
pub(super) const CONSERVATION_SLACK_CAP: f64 = 1.0 - 1e-6;
pub(super) const MAX_CONSERVATION_DYNAMISM: u128 = 1_000_000;
pub(super) const MAX_CHAIN_COEFF: i128 = 1_000_000_000_000;
pub(super) const MAX_STEP_MULT: i128 = 1_000_000;
const AGGR_SCORE_SCALES: [i128; 3] = [1, 2, 4];

#[derive(Clone, Copy)]
pub(super) struct Partner {
    pub(super) base_idx: usize,
    pub(super) coeff: i128,
    pub(super) slack: f64,
    pub(super) bad_cont: usize,
    pub(super) cont_count: usize,
    pub(super) len: usize,
}

#[derive(Default)]
pub(super) struct PartnerBuckets {
    pub(super) pos: Vec<Partner>,
    pub(super) neg: Vec<Partner>,
}

struct TripletPartnerPair<'a> {
    seed: &'a separate::BaseInequality,
    v1: column::Id,
    c1: i128,
    v2: column::Id,
    c2: i128,
    b1: &'a separate::BaseInequality,
    b2: &'a separate::BaseInequality,
}

pub(super) fn collect_aggregated_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut index: BTreeMap<column::Id, PartnerBuckets> = BTreeMap::new();
    let mut seeds: Vec<(bool, f64, usize, usize, usize)> = Vec::new();

    for (base_idx, base) in bases.iter().enumerate() {
        if *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4),
        );
        let mut act = 0.0_f64;
        let mut cont_count = 0_usize;
        let mut bad_cont = 0_usize;
        let mut unbounded = false;
        for (col, coeff) in base.derivation.terms() {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            act += (coeff as f64) * val;
            if env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
            {
                cont_count = cont_count.saturating_add(1);
                if let Some((is_unbounded, _)) = seed::continuous_penalty(env, col, coeff, val) {
                    bad_cont = bad_cont.saturating_add(1);
                    if is_unbounded {
                        unbounded = true;
                    }
                }
            }
        }
        let slack = ((base.derivation.upper() as f64) - act).max(0.0);
        if !slack.is_finite() {
            continue;
        }
        if unbounded || bad_cont > 0 {
            seeds.push((unbounded, slack, bad_cont, base.derivation.len(), base_idx));
        }
        if slack < TIGHT_SLACK && cont_count > 0 {
            for (col, coeff) in base.derivation.terms() {
                if env
                    .model
                    .problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
                {
                    let partner = Partner {
                        base_idx,
                        coeff,
                        slack,
                        bad_cont,
                        cont_count,
                        len: base.derivation.len(),
                    };
                    let bucket = index.entry(col).or_default();
                    if coeff >= 0 {
                        bucket.pos.push(partner);
                    } else {
                        bucket.neg.push(partner);
                    }
                }
            }
        }
    }

    let cmp_partner = |l: &Partner, r: &Partner| {
        l.bad_cont
            .cmp(&r.bad_cont)
            .then_with(|| l.slack.total_cmp(&r.slack))
            .then_with(|| l.cont_count.cmp(&r.cont_count))
            .then_with(|| l.len.cmp(&r.len))
            .then_with(|| l.base_idx.cmp(&r.base_idx))
    };
    for bucket in index.values_mut() {
        bucket.pos.sort_by(cmp_partner);
        bucket.neg.sort_by(cmp_partner);
    }
    seeds.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
    });

    let rem_after_scan = env.control.budget.saturating_sub(*work);
    let aggr_deadline = (*work).saturating_add(rem_after_scan.saturating_mul(2).div_ceil(3));
    let total_seeds = seeds.len();
    let mut aggregated = Vec::new();
    for (seed_pos, &(_, _, _, _, seed_idx)) in seeds.iter().enumerate() {
        if *work >= aggr_deadline || env.is_cancelled() {
            break;
        }
        let Some(seed) = bases.get(seed_idx) else {
            continue;
        };
        let rem_seeds = u64::try_from(total_seeds.saturating_sub(seed_pos))
            .unwrap_or(1)
            .max(1);
        let seed_share = aggr_deadline.saturating_sub(*work).div_ceil(rem_seeds);
        let seed_deadline = (*work).saturating_add(seed_share).min(aggr_deadline);
        let Some(agg) = seed::aggregate_seed(env, seed, bases, &index, work, seed_deadline) else {
            continue;
        };
        aggregated.push(agg);
    }

    if *work < env.control.budget && !env.is_cancelled() {
        let triplets = collect_triplet_bases(env, bases, &index, &seeds, work);
        aggregated.extend(triplets);
    }

    aggregated
}

fn collect_triplet_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<column::Id, PartnerBuckets>,
    seeds: &[(bool, f64, usize, usize, usize)],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut bin_cache: BTreeMap<usize, Vec<column::Id>> = BTreeMap::new();
    let mut scored_results: Vec<(f64, usize, usize, usize, separate::BaseInequality)> = Vec::new();
    let total_seeds = seeds.len();

    for (seed_pos, &(_, _, _, _, seed_idx)) in seeds.iter().enumerate() {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(seed) = bases.get(seed_idx) else {
            continue;
        };
        let rem_seeds = u64::try_from(total_seeds.saturating_sub(seed_pos))
            .unwrap_or(1)
            .max(1);
        let seed_share = env.control.budget.saturating_sub(*work).div_ceil(rem_seeds);
        let seed_deadline = (*work).saturating_add(seed_share).min(env.control.budget);
        *work = work.saturating_add(
            u64::try_from(seed.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        let targets = collect_triplet_targets(env, seed, index);
        if targets.len() < 2 || *work >= seed_deadline {
            continue;
        }
        bin_cache.entry(seed_idx).or_insert_with(|| {
            *work = work.saturating_add(
                u64::try_from(seed.derivation.len())
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1),
            );
            fractional_binary_cols(env, seed)
        });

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
                    bin_cache.entry(p1_ent.base_idx).or_insert_with(|| {
                        *work = work.saturating_add(
                            u64::try_from(b1.derivation.len())
                                .unwrap_or(1)
                                .div_ceil(4)
                                .max(1),
                        );
                        fractional_binary_cols(env, b1)
                    });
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
                        bin_cache.entry(p2_ent.base_idx).or_insert_with(|| {
                            *work = work.saturating_add(
                                u64::try_from(b2.derivation.len())
                                    .unwrap_or(1)
                                    .div_ceil(4)
                                    .max(1),
                            );
                            fractional_binary_cols(env, b2)
                        });
                        let seed_bins = bin_cache.get(&seed_idx).map_or(&[][..], Vec::as_slice);
                        let bins_1 = bin_cache
                            .get(&p1_ent.base_idx)
                            .map_or(&[][..], Vec::as_slice);
                        let bins_2 = bin_cache
                            .get(&p2_ent.base_idx)
                            .map_or(&[][..], Vec::as_slice);
                        *work = work.saturating_add(
                            u64::try_from(seed_bins.len().saturating_add(bins_1.len()))
                                .unwrap_or(1)
                                .div_ceil(8)
                                .max(1),
                        );
                        if !shares_frac_binary(seed_bins, bins_1, bins_2) {
                            continue;
                        }

                        let ctx = TripletPartnerPair {
                            seed,
                            v1,
                            c1,
                            v2,
                            c2,
                            b1,
                            b2,
                        };
                        if let Some((eff_sq, bad_after, cand_base)) =
                            evaluate_triplet(env, bases, &ctx, work, p1_deadline)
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

fn collect_triplet_targets(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    index: &BTreeMap<column::Id, PartnerBuckets>,
) -> Vec<(column::Id, i128)> {
    let mut ranked: Vec<(bool, f64, u128, column::Id, i128)> = Vec::new();
    for (col, coeff) in seed.derivation.terms() {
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
    ranked
        .into_iter()
        .map(|(_, _, _, col, coeff)| (col, coeff))
        .collect()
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

fn shares_frac_binary(a: &[column::Id], b: &[column::Id], c: &[column::Id]) -> bool {
    has_common_col(a, b) || has_common_col(a, c) || has_common_col(b, c)
}

fn coeff_of(deriv: &exact::Derivation, col: column::Id) -> i128 {
    deriv.terms().find(|&(c, _)| c == col).map_or(0, |(_, v)| v)
}

fn solve_two_row_weights(
    c1: i128,
    c2: i128,
    p1: i128,
    q1: i128,
    p2: i128,
    q2: i128,
) -> Option<(i128, i128, i128)> {
    let (wb, w1, w2) = if q1 == 0 && q2 == 0 {
        if (c1 > 0 && p1 >= 0) || (c1 < 0 && p1 <= 0) || (c2 > 0 && p2 >= 0) || (c2 < 0 && p2 <= 0)
        {
            return None;
        }
        let g1 = integer::gcd_u128(c1.unsigned_abs(), p1.unsigned_abs());
        let g2 = integer::gcd_u128(c2.unsigned_abs(), p2.unsigned_abs());
        let d1 = i128::try_from(p1.unsigned_abs() / g1).ok()?;
        let n1 = i128::try_from(c1.unsigned_abs() / g1).ok()?;
        let d2 = i128::try_from(p2.unsigned_abs() / g2).ok()?;
        let n2 = i128::try_from(c2.unsigned_abs() / g2).ok()?;
        let g_lcm = integer::gcd_u128(d1.unsigned_abs(), d2.unsigned_abs());
        let g_lcm_i = i128::try_from(g_lcm).ok().filter(|&v| v > 0)?;
        let wb = (d1 / g_lcm_i).checked_mul(d2)?;
        let w1 = n1.checked_mul(wb / d1)?;
        let w2 = n2.checked_mul(wb / d2)?;
        (wb, w1, w2)
    } else {
        let mut det = p1.checked_mul(p2)?.checked_sub(q1.checked_mul(q2)?)?;
        let mut num1 = q2.checked_mul(c2)?.checked_sub(p2.checked_mul(c1)?)?;
        let mut num2 = q1.checked_mul(c1)?.checked_sub(p1.checked_mul(c2)?)?;
        if det == 0 {
            return None;
        }
        if det < 0 {
            det = det.checked_neg()?;
            num1 = num1.checked_neg()?;
            num2 = num2.checked_neg()?;
        }
        if num1 <= 0 || num2 <= 0 {
            return None;
        }
        let g12 = integer::gcd_u128(det.unsigned_abs(), num1.unsigned_abs());
        let g = integer::gcd_u128(g12, num2.unsigned_abs());
        let g_i128 = i128::try_from(g).ok().filter(|&v| v > 0)?;
        (det / g_i128, num1 / g_i128, num2 / g_i128)
    };

    if wb <= 0
        || w1 <= 0
        || w2 <= 0
        || wb > MAX_TRIPLET_WEIGHT
        || w1 > MAX_TRIPLET_WEIGHT
        || w2 > MAX_TRIPLET_WEIGHT
    {
        return None;
    }
    let m1 = (w1 as f64) / (wb as f64);
    let m2 = (w2 as f64) / (wb as f64);
    if !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m1)
        || !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m2)
    {
        return None;
    }

    Some((wb, w1, w2))
}

fn evaluate_triplet(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    ctx: &TripletPartnerPair<'_>,
    work: &mut u64,
    budget: u64,
) -> Option<(f64, usize, separate::BaseInequality)> {
    *work = work.saturating_add(1);
    let p1 = coeff_of(&ctx.b1.derivation, ctx.v1);
    let q1 = coeff_of(&ctx.b1.derivation, ctx.v2);
    let p2 = coeff_of(&ctx.b2.derivation, ctx.v2);
    let q2 = coeff_of(&ctx.b2.derivation, ctx.v1);
    let (wb, w1, w2) = solve_two_row_weights(ctx.c1, ctx.c2, p1, q1, p2, q2)?;

    let joined_01 = separate::join_validity(ctx.seed.validity, ctx.b1.validity, env.scope.lineage)?;
    let joined_val = separate::join_validity(joined_01, ctx.b2.validity, env.scope.lineage)?;

    let combine_scan = ctx
        .seed
        .derivation
        .len()
        .saturating_add(ctx.b1.derivation.len())
        .saturating_add(ctx.b2.derivation.len());
    *work = work.saturating_add(u64::try_from(combine_scan).unwrap_or(1).div_ceil(8).max(1));
    let scaled_base = ctx.seed.derivation.scale(wb)?;
    let step1 = scaled_base.plus(&ctx.b1.derivation, w1)?;
    let combined_deriv = step1.plus(&ctx.b2.derivation, w2)?;
    if combined_deriv.is_empty()
        || coeff_of(&combined_deriv, ctx.v1) != 0
        || coeff_of(&combined_deriv, ctx.v2) != 0
    {
        return None;
    }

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
    let (eff_sq, bad_after) = score_aggregated_candidate(env, bases, &cand_base, work, budget);

    Some((eff_sq, bad_after, cand_base))
}

pub(super) fn score_aggregated_candidate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    cand: &separate::BaseInequality,
    work: &mut u64,
    budget: u64,
) -> (f64, usize) {
    let mut bad_cont = 0_usize;
    for (col, coeff) in cand.derivation.terms() {
        if env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
        {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            if seed::continuous_penalty(env, col, coeff, val).is_some() {
                bad_cont = bad_cont.saturating_add(1);
            }
        }
    }
    let score_budget = (*work)
        .saturating_add(
            u64::try_from(cand.derivation.len().saturating_mul(6).max(24)).unwrap_or(24),
        )
        .min(budget);
    let best_eff_sq = mir::transform::MirTransformed::from_base_with_mode(
        env,
        bases,
        cand,
        mir::transform::PremiseMode::SteeringOnly,
    )
    .and_then(|t| {
        let st = mir::steering::MirSteering::from_transformed(&t, env.relaxation.point)?;
        let scored = mir::steering::select_divisor_steering(
            env,
            &t,
            &st,
            &AGGR_SCORE_SCALES,
            work,
            score_budget,
        );
        scored.first().map(|&(eff_sq, _, _)| eff_sq)
    })
    .unwrap_or(0.0);

    (best_eff_sq, bad_cont)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::cut;
    use milp_model::kernel::{model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::exact;
    use crate::families::mir::aggr as mir_aggr;
    use crate::pool;
    use crate::settings;

    #[test]
    fn triplet_scan_prices_skipped_candidates_without_unpriced_work() {
        let mut b = builder::Builder::new();
        let b0 = b.add_binary().expect("b0");
        let b1 = b.add_binary().expect("b1");
        let b2 = b.add_binary().expect("b2");
        let c1 = b.add_continuous(0, 100).expect("c1");
        let c2 = b.add_continuous(0, 100).expect("c2");
        // Seed row with two unbounded-slack continuous vars c1, c2 and binary b0:
        // c1 + c2 + b0 <= 10
        b.add_linear_domain(
            vec![(c1, 1), (c2, 1), (b0, 1)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("seed");
        // Tight partner rows using disjoint binaries b1, b2 (so shares_frac_binary is false):
        // -c1 + 2 b1 <= 0, -c2 + 2 b2 <= 0
        b.add_linear_domain(
            vec![(c1, -1), (b1, 2)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("p1");
        b.add_linear_domain(
            vec![(c2, -1), (b2, 2)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("p2");
        b.add_level(
            objective::Sense::Minimize,
            [(b0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        // b0=0.5, b1=0.5, b2=0.5, c1=1.0, c2=1.0 -> p1 and p2 are tight, seed has positive slack.
        let point = vec![0.5, 0.5, 0.5, 1.0, 1.0];
        let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, 10_000, None));

        let mut work = 0_u64;
        let _ = mir_aggr::collect_aggregated_bases(&env, &bases, &mut work);
        assert!(work > bases.len() as u64);
    }

    #[test]
    fn aggregation_handles_more_than_four_targets_without_truncation_cliff() {
        let mut b = builder::Builder::new();
        let b0 = b.add_binary().expect("b0");
        let mut conts = Vec::with_capacity(6);
        for _ in 0..6 {
            conts.push(b.add_continuous(0, 100).expect("c"));
        }
        // Seed: sum_{i=0..6} c_i + 10*b0 <= 5
        let mut seed_terms: Vec<_> = conts.iter().map(|&c| (c, 1_i64)).collect();
        seed_terms.push((b0, 10));
        b.add_linear_domain(
            seed_terms,
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("seed");
        for (idx, &c) in conts.iter().enumerate() {
            let b_coeff = if idx == 5 { 3_i64 } else { 4_i64 };
            b.add_linear_domain(
                vec![(c, -25), (b0, b_coeff)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(
                    10_u32 + u32::try_from(idx).expect("idx"),
                )),
            )
            .expect("partner");
        }
        b.add_level(
            objective::Sense::Minimize,
            [(b0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        // At b0 = 0.45: c0..c4 = 0.072 (slack 0 on -25*c + 4*b0 <= 0) and c5 = 0.054
        // (slack 0 on -25*c5 + 3*b0 <= 0), so all 6 continuous vars are interior targets.
        let point = vec![0.45, 0.072, 0.072, 0.072, 0.072, 0.072, 0.054];
        let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, 50_000, None));
        let mut work = 0_u64;
        let agg = mir_aggr::collect_aggregated_bases(&env, &bases, &mut work);
        assert!(!agg.is_empty());
        assert!(work <= 50_000);
    }

    #[test]
    fn conservation_chain_telescopes_across_k_ladder_and_feeds_cut_round() {
        for k in [3_usize, 4, 6] {
            let mut b = builder::Builder::new();
            let xs: Vec<_> = (0..k).map(|_| b.add_binary().expect("x")).collect();
            let mut zs = Vec::with_capacity(k + 1);
            zs.push(b.add_continuous(0, 25).expect("z0"));
            for _ in 1..=k {
                zs.push(b.add_continuous(0, 25).expect("zk"));
            }
            let weight = match k {
                3 => 10_i64,
                4 => 8_i64,
                _ => 6_i64,
            };
            // z_0 = 0 via tight equality row (giving z_0 degree 2) plus chain rows:
            // z_{t-1} - z_t + weight * x_{t-1} = 0 for t = 1..=k.
            b.add_linear_domain(
                vec![(*zs.first().expect("z0"), 1)],
                domain::Range::Equal(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("z0_fix");
            for (t, (pair, &x)) in zs.windows(2).zip(xs.iter()).enumerate() {
                let (Some(&z_prev), Some(&z_next)) = (pair.first(), pair.get(1)) else {
                    continue;
                };
                b.add_linear_domain(
                    vec![(z_prev, 1), (z_next, -1), (x, weight)],
                    domain::Range::Equal(0),
                    constraint::Origin::Model(constraint::Tag::new(
                        10_u32 + u32::try_from(t).expect("tag"),
                    )),
                )
                .expect("chain_row");
            }
            // Maximize sum x_j so LP puts each x_j = 25 / (k * weight) and z_k = 25.
            b.add_level(
                objective::Sense::Maximize,
                xs.iter().map(|&x| (x, 1)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

            let x_val = 25.0_f64 / ((k as f64) * (weight as f64));
            let mut point = vec![x_val; k];
            for t in 0..=k {
                point.push((t as f64) * (weight as f64) * x_val);
            }
            let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cut_settings, 50_000, None));

            let mut work = 0_u64;
            let cons =
                mir_aggr::chain::collect_conservation_chain_bases(&env, &bases, &mut work, 50_000)
                    .bases;
            assert!(
                !cons.is_empty(),
                "K={k}: expected telescoped pure-integer knapsack base"
            );
            assert!(work > 0 && work <= 50_000);
            let expected_terms: Vec<_> = xs.iter().map(|&x| (x, i128::from(weight))).collect();
            let found_knapsack = cons.iter().find(|base| {
                base.derivation.upper() == 25
                    && base.derivation.terms().collect::<Vec<_>>() == expected_terms
            });
            let ks_base = found_knapsack.expect("telescoped pure-integer knapsack sum p_j x <= 25");
            assert_eq!(ks_base.rows.len(), k);

            // Tiny budget bounds cleanly without blowup.
            let mut tight_work = 0_u64;
            let _ =
                mir_aggr::chain::collect_conservation_chain_bases(&env, &bases, &mut tight_work, 2);
            assert!(tight_work <= 3);

            // CutRound feeds telescoped knapsack into Knapsack/Mir/StrongCg and emits pure-integer cut.
            let mut ks_pol = policy::CutsPolicy::default();
            ks_pol.family_bits = (1_u32 << cut::SeparatorSlot::Knapsack.bit())
                | (1_u32 << cut::SeparatorSlot::Mir.bit())
                | (1_u32 << cut::SeparatorSlot::StrongCg.bit());
            let mut cut_pool = pool::CutPool::with_capacity(64);
            let out = round::CutRound::new(ks_pol).run(
                round::CutRoundInput::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                    scheduler::RoundBudget::new(
                        16,
                        512,
                        clock::DetClock::work_units_to_sub_ticks(8_192),
                    ),
                    settings::CutSettings::from_policy(ks_pol),
                ),
                &[],
                None,
                &mut cut_pool,
                &mut det,
            );
            assert!(
                out.accepted.iter().any(|c| {
                    c.slot() == cut::SeparatorSlot::Knapsack && c.efficacy(&point) > 0.0
                }),
                "K={k}: expected violated Knapsack cut from telescoped chain: {:?}",
                out.accepted
            );
        }
    }

    #[test]
    fn conservation_chain_closes_cycle_and_rejects_degree_three_branch() {
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let z0 = b.add_continuous(0, 10).expect("z0");
        let z1 = b.add_continuous(0, 10).expect("z1");
        let z2 = b.add_continuous(0, 10).expect("z2");
        // Closed cycle:
        // z0 - z1 + 2*x0 = 0
        // z1 - z2 + 2*x1 = 0
        // z2 - z0 + 2*x2 = 1   => sum yields 2*(x0 + x1 + x2) <= 1 (x0+x1+x2 = 0).
        b.add_linear_domain(
            vec![(z0, 1), (z1, -1), (x0, 2)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear_domain(
            vec![(z1, 1), (z2, -1), (x1, 2)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_linear_domain(
            vec![(z2, 1), (z0, -1), (x2, 2)],
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("c2");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = [0.25_f64, 0.25, 0.0, 0.0, 0.5, 1.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let mut work = 0_u64;
        let closed =
            mir_aggr::chain::collect_conservation_chain_bases(&env, &bases, &mut work, 10_000)
                .bases;
        assert!(
            closed.iter().any(|base| {
                base.derivation.upper() == 1
                    && base.derivation.terms().collect::<Vec<_>>()
                        == vec![(x0, 2), (x1, 2), (x2, 2)]
            }),
            "expected closed-cycle pure-integer base 2*x0+2*x1+2*x2 <= 1: {closed:?}"
        );

        // Now give z1 degree 3 across equalities -> telescoping through z1 must stop.
        let mut b3 = builder::Builder::new();
        let bx0 = b3.add_binary().expect("x0");
        let bx1 = b3.add_binary().expect("x1");
        let bz0 = b3.add_continuous(0, 10).expect("z0");
        let bz1 = b3.add_continuous(0, 10).expect("z1");
        let bz2 = b3.add_continuous(0, 10).expect("z2");
        b3.add_linear_domain(
            vec![(bz0, 1), (bz1, -1), (bx0, 4)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        b3.add_linear_domain(
            vec![(bz1, 1), (bz2, -1), (bx1, 4)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("r1");
        b3.add_linear_domain(
            vec![(bz1, 1), (bx0, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("r2_deg3");
        b3.add_level(
            objective::Sense::Maximize,
            [(bx0, 1), (bx1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob3 = b3.build().expect("prob3");
        let col3 = exact::read_col_bound_sides(&prob3);
        let row3 = exact::read_row_bound_sides(&prob3);
        let bases3 = separate::collect_base_inequalities(&prob3, &row3, prob3.validity());
        let pt3 = [0.0_f64, 1.0, 0.0, 1.0, 5.0];
        let env3 = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob3, &st),
            separate::RelaxationState::new(&col3, &row3, &pt3),
            separate::SeparationScope::root(prob3.validity(), objective::LevelId::new(0)),
        );
        let mut work3 = 0_u64;
        let blocked =
            mir_aggr::chain::collect_conservation_chain_bases(&env3, &bases3, &mut work3, 10_000)
                .bases;
        assert!(
            blocked.is_empty(),
            "degree-3 linking continuous variable must not telescope: {blocked:?}"
        );
    }
}
