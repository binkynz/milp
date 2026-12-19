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
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_exact::integer;

use crate::cuts::{cut, exact, mir, scheduler, separate};

// Mathematical aggregation chain depth (up to 2 partner elimination steps).
const AGGR_CHAIN_DEPTH: usize = 2;
const MAX_TRIPLET_WEIGHT: i128 = 1_000_000_000;
const MIN_TRIPLET_MULT: f64 = 1e-6;
const MAX_TRIPLET_MULT: f64 = 1e6;
const FRAC_BIN_TOL: f64 = 1e-5;
const TIGHT_SLACK: f64 = 1e-4;
const BOUND_DIST_EPS: f64 = 0.05;
const BOUND_VIOL_TOL: f64 = 1e-5;
const CONSERVATION_SLACK_CAP: f64 = 1.0 - 1e-6;
const MAX_CONSERVATION_DYNAMISM: u128 = 1_000_000;
const MAX_CHAIN_COEFF: i128 = 1_000_000_000_000;
const MAX_STEP_MULT: i128 = 1_000_000;
const AGGR_SCORE_SCALES: [i128; 3] = [1, 2, 4];

#[derive(Clone, Copy)]
struct Partner {
    base_idx: usize,
    coeff: i128,
    slack: f64,
    bad_cont: usize,
    cont_count: usize,
    len: usize,
}

#[derive(Default)]
struct PartnerBuckets {
    pos: Vec<Partner>,
    neg: Vec<Partner>,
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
                if let Some((is_unbounded, _)) = continuous_penalty(env, col, coeff, val) {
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
        let Some(agg) = aggregate_seed(env, seed, bases, &index, work, seed_deadline) else {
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
            continuous_penalty(env, col, coeff, val).unwrap_or((false, 0.0));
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

fn shares_frac_binary(a: &[column::Id], b: &[column::Id], c: &[column::Id]) -> bool {
    let in_b = |col: &column::Id| b.binary_search(col).is_ok();
    let in_c = |col: &column::Id| c.binary_search(col).is_ok();
    a.iter().any(|col| in_b(col) || in_c(col)) || b.iter().any(in_c)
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

fn score_aggregated_candidate(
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
            if continuous_penalty(env, col, coeff, val).is_some() {
                bad_cont = bad_cont.saturating_add(1);
            }
        }
    }
    let score_budget = (*work)
        .saturating_add(
            u64::try_from(cand.derivation.len().saturating_mul(6).max(24)).unwrap_or(24),
        )
        .min(budget);
    let best_eff_sq =
        mir::MirTransformed::from_base_with_mode(env, bases, cand, mir::PremiseMode::SteeringOnly)
            .and_then(|t| {
                let st = mir::MirSteering::from_transformed(&t, env.relaxation.point)?;
                let scored = mir::select_divisor_steering(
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

fn aggregate_seed(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<column::Id, PartnerBuckets>,
    work: &mut u64,
    seed_deadline: u64,
) -> Option<separate::BaseInequality> {
    let mut current = seed.clone();
    let mut used = Vec::new();
    let mut best_overall: Option<(f64, separate::BaseInequality)> = None;

    for _step in 0..AGGR_CHAIN_DEPTH {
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
                let (eff_sq, bad_after) =
                    score_aggregated_candidate(env, bases, &cand_base, work, target_deadline);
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

fn continuous_penalty(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    val: f64,
) -> Option<(bool, f64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (lo, hi) = (sides.exact_lower(), sides.exact_upper());
    let has_vub =
        separate::vub_of_col(env.vubs(), col, env.scope.level, env.scope.lineage).is_some();
    if lo.is_none() && hi.is_none() && !has_vub {
        return Some((true, 100.0 + (coeff.abs() as f64)));
    }
    let dist_lo = lo.map_or(f64::INFINITY, |l| (val - (l as f64)).max(0.0));
    let dist_hi = hi.map_or(f64::INFINITY, |u| ((u as f64) - val).max(0.0));
    let min_dist = dist_lo.min(dist_hi);

    (min_dist > BOUND_DIST_EPS).then_some((false, min_dist))
}

#[derive(Clone, Copy)]
struct EqPair {
    upper_idx: usize,
    lower_idx: usize,
}

#[derive(Clone, Copy)]
struct ContOcc {
    eq_idx: usize,
    coeff_in_upper: i128,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowTightness {
    Tight,
    Slack,
}

struct ChainIndex<'a> {
    bases: &'a [separate::BaseInequality],
    eq_pairs: &'a [EqPair],
    cont_occ: &'a BTreeMap<column::Id, Vec<ContOcc>>,
    eq_tight: &'a [RowTightness],
    nonzero_obj: Option<&'a [bool]>,
}

#[derive(Clone, Copy)]
struct EndpointSub {
    col: column::Id,
    coeff: i128,
    side: domain::Side,
    bound: i64,
}

#[derive(Clone, Copy)]
struct StartSeed {
    eq_idx: usize,
    base_idx: usize,
    endpoint: Option<(column::Id, domain::Side, i64)>,
    link_col: column::Id,
}

struct ChainState<'a> {
    terms: &'a BTreeMap<column::Id, i128>,
    upper: i128,
    rows: &'a [(cut::RowPremise, i128)],
    validity: validity::Validity,
}

type ChainCandidateKey = (Vec<(column::Id, i128)>, i128);
type ChainCandidateMap = BTreeMap<ChainCandidateKey, (f64, usize, separate::BaseInequality)>;

/// Output of a budgeted degree-2 conservation-chain telescoping scan.
pub(super) struct ConservationChainResult {
    pub(super) bases: Vec<separate::BaseInequality>,
    pub(super) presence: Option<scheduler::ConservationPresence>,
}

/// Telescopes degree-2 continuous (and zero-cost implied-integer) conservation equality chains
/// whose endpoints sit at finite bounds (or close cyclically) into tight pure-integer
/// [`separate::BaseInequality`] rows.
pub(super) fn collect_conservation_chain_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    work: &mut u64,
    budget: u64,
) -> ConservationChainResult {
    let empty_with = |presence: Option<scheduler::ConservationPresence>| ConservationChainResult {
        bases: Vec::new(),
        presence,
    };
    if bases.len() < 2 {
        return empty_with(Some(scheduler::ConservationPresence::Absent));
    }
    if *work >= budget || env.is_cancelled() {
        return empty_with(None);
    }

    let mut by_cid: BTreeMap<constraint::Id, (Option<usize>, Option<usize>)> = BTreeMap::new();
    for (base_idx, base) in bases.iter().enumerate() {
        if base_idx.is_multiple_of(8) {
            if *work >= budget || env.is_cancelled() {
                return empty_with(None);
            }
            *work = work.saturating_add(1);
        }
        let [
            (
                cut::RowPremise::Problem {
                    constraint: cid,
                    side,
                    divisor: 1,
                    ..
                },
                1,
            ),
        ] = base.rows.as_slice()
        else {
            continue;
        };
        let Some(rs) = env.relaxation.row_sides.get(cid.slot()) else {
            continue;
        };
        let (Some(lo), Some(hi)) = (rs.exact_lower(), rs.exact_upper()) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        let slot = by_cid.entry(*cid).or_insert((None, None));
        match side {
            domain::Side::Upper => {
                if slot.0.is_none() {
                    slot.0 = Some(base_idx);
                }
            }
            domain::Side::Lower => {
                if slot.1.is_none() {
                    slot.1 = Some(base_idx);
                }
            }
        }
    }

    let eq_pairs: Vec<EqPair> = by_cid
        .into_values()
        .filter_map(|(u, l)| {
            Some(EqPair {
                upper_idx: u?,
                lower_idx: l?,
            })
        })
        .collect();
    if *work >= budget || env.is_cancelled() {
        return empty_with(None);
    }
    if eq_pairs.len() < 2 {
        return empty_with(Some(scheduler::ConservationPresence::Absent));
    }

    let mut cont_occ: BTreeMap<column::Id, Vec<ContOcc>> = BTreeMap::new();
    let mut eq_tight = vec![RowTightness::Slack; eq_pairs.len()];
    let mut eq_conts: Vec<Vec<(column::Id, i128)>> = vec![Vec::new(); eq_pairs.len()];

    for (eq_idx, pair) in eq_pairs.iter().enumerate() {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        let Some(upper_base) = bases.get(pair.upper_idx) else {
            continue;
        };
        *work = work.saturating_add(
            u64::try_from(upper_base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        let mut act = 0.0_f64;
        let mut row_cont = Vec::new();
        for (col, coeff) in upper_base.derivation.terms() {
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            act += (coeff as f64) * val;
            if is_continuous_col(env, col) {
                row_cont.push((col, coeff));
                cont_occ.entry(col).or_default().push(ContOcc {
                    eq_idx,
                    coeff_in_upper: coeff,
                });
            }
        }
        let is_tight =
            act.is_finite() && ((upper_base.derivation.upper() as f64) - act).abs() <= TIGHT_SLACK;
        if let Some(slot) = eq_tight.get_mut(eq_idx) {
            *slot = if is_tight {
                RowTightness::Tight
            } else {
                RowTightness::Slack
            };
        }
        if let Some(slot) = eq_conts.get_mut(eq_idx) {
            *slot = row_cont;
        }
    }

    if *work >= budget || env.is_cancelled() {
        return empty_with(None);
    }
    let has_deg2_int = cont_occ.iter().any(|(&col, occ)| {
        occ.len() == 2
            && env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() != column::Integrality::Continuous)
    });
    let nonzero_obj_vec = if has_deg2_int {
        let nonzero = collect_nonzero_objective_cols(env, work);
        cont_occ.retain(|&col, _| !is_nonzero_obj_integer(env, &nonzero, col));
        for row_cont in &mut eq_conts {
            row_cont.retain(|&(col, _)| !is_nonzero_obj_integer(env, &nonzero, col));
        }
        if *work >= budget || env.is_cancelled() {
            return empty_with(None);
        }
        Some(nonzero)
    } else {
        None
    };
    if !cont_occ.values().any(|occ| occ.len() == 2) {
        return empty_with(Some(scheduler::ConservationPresence::Absent));
    }

    let chain_idx = ChainIndex {
        bases,
        eq_pairs: &eq_pairs,
        cont_occ: &cont_occ,
        eq_tight: &eq_tight,
        nonzero_obj: nonzero_obj_vec.as_deref(),
    };
    let mut candidates: ChainCandidateMap = BTreeMap::new();

    for (start_eq, pair) in eq_pairs.iter().enumerate() {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        if eq_tight.get(start_eq).copied() != Some(RowTightness::Tight) {
            continue;
        }
        let Some(row_cont) = eq_conts.get(start_eq) else {
            continue;
        };
        match row_cont.as_slice() {
            [(c0, a0), (c1, a1)] => {
                for &((z_start, a_start), (z_link, _)) in
                    &[((*c0, *a0), (*c1, *a1)), ((*c1, *a1), (*c0, *a0))]
                {
                    if *work >= budget || env.is_cancelled() {
                        break;
                    }
                    if !cont_occ.get(&z_link).is_some_and(|occ| occ.len() == 2) {
                        continue;
                    }
                    for (side, bound) in matching_endpoint_bounds(env, z_start) {
                        if *work >= budget || env.is_cancelled() {
                            break;
                        }
                        let use_upper = (side == domain::Side::Lower) == (a_start > 0);
                        let base_idx = if use_upper {
                            pair.upper_idx
                        } else {
                            pair.lower_idx
                        };
                        telescope_from_start(
                            env,
                            &chain_idx,
                            StartSeed {
                                eq_idx: start_eq,
                                base_idx,
                                endpoint: Some((z_start, side, bound)),
                                link_col: z_link,
                            },
                            work,
                            budget,
                            &mut candidates,
                        );
                    }
                }
            }
            [(z_link, _)] => {
                if !cont_occ.get(z_link).is_some_and(|occ| occ.len() == 2) {
                    continue;
                }
                for base_idx in [pair.upper_idx, pair.lower_idx] {
                    if *work >= budget || env.is_cancelled() {
                        break;
                    }
                    telescope_from_start(
                        env,
                        &chain_idx,
                        StartSeed {
                            eq_idx: start_eq,
                            base_idx,
                            endpoint: None,
                            link_col: *z_link,
                        },
                        work,
                        budget,
                        &mut candidates,
                    );
                }
            }
            _ => {}
        }
    }

    let mut sorted: Vec<(f64, usize, usize, separate::BaseInequality)> = candidates
        .into_values()
        .enumerate()
        .map(|(idx, (slack, row_len, base))| (slack, base.derivation.len(), row_len + idx, base))
        .collect();
    sorted.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });
    ConservationChainResult {
        bases: sorted.into_iter().map(|(_, _, _, base)| base).collect(),
        presence: Some(scheduler::ConservationPresence::Present),
    }
}

fn collect_nonzero_objective_cols(env: &separate::SeparationEnv<'_>, work: &mut u64) -> Vec<bool> {
    let mut nonzero = vec![false; env.model.problem.columns().len()];
    for obj in env.model.problem.objectives().objectives() {
        let terms = obj.terms();
        *work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(0).div_ceil(8).max(1));
        for &(col, coeff) in terms {
            if coeff != 0
                && let Some(slot) = nonzero.get_mut(col.slot())
            {
                *slot = true;
            }
        }
    }
    nonzero
}

fn is_nonzero_obj_integer(
    env: &separate::SeparationEnv<'_>,
    nonzero_obj: &[bool],
    col: column::Id,
) -> bool {
    let Some(c) = env.model.problem.columns().get(col) else {
        return false;
    };
    c.integrality() != column::Integrality::Continuous
        && nonzero_obj.get(col.slot()).copied().unwrap_or(false)
}

fn is_linking_col(
    env: &separate::SeparationEnv<'_>,
    nonzero_obj: Option<&[bool]>,
    col: column::Id,
) -> bool {
    is_continuous_col(env, col)
        && !nonzero_obj.is_some_and(|flags| is_nonzero_obj_integer(env, flags, col))
}

fn is_continuous_col(env: &separate::SeparationEnv<'_>, col: column::Id) -> bool {
    let Some(c) = env.model.problem.columns().get(col) else {
        return false;
    };
    if c.integrality() == column::Integrality::Continuous {
        return true;
    }
    // Presolve upgrades integer-coefficient conservation variables to `Integer` via implied
    // integrality; treat non-binary general integer linking variables identically when they
    // are not binary `{0, 1}`.
    !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col)
}

fn is_near_lower(val: f64, lo: i64) -> bool {
    let lo_f = lo as f64;
    val.is_finite() && val >= lo_f - BOUND_VIOL_TOL && (val - lo_f) <= BOUND_DIST_EPS
}

fn is_near_upper(val: f64, hi: i64) -> bool {
    let hi_f = hi as f64;
    val.is_finite() && val <= hi_f + BOUND_VIOL_TOL && (hi_f - val) <= BOUND_DIST_EPS
}

fn matching_endpoint_bounds(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
) -> Vec<(domain::Side, i64)> {
    let mut out = Vec::with_capacity(2);
    let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
        return out;
    };
    let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    if let Some(lo) = sides.exact_lower()
        && is_near_lower(val, lo)
    {
        out.push((domain::Side::Lower, lo));
    }
    if let Some(hi) = sides.exact_upper()
        && is_near_upper(val, hi)
    {
        out.push((domain::Side::Upper, hi));
    }
    out
}

fn matching_bound_for_coeff(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
) -> Option<(domain::Side, i64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    if coeff > 0 {
        let lo = sides.exact_lower()?;
        is_near_lower(val, lo).then_some((domain::Side::Lower, lo))
    } else if coeff < 0 {
        let hi = sides.exact_upper()?;
        is_near_upper(val, hi).then_some((domain::Side::Upper, hi))
    } else {
        None
    }
}

fn telescope_from_start(
    env: &separate::SeparationEnv<'_>,
    idx: &ChainIndex<'_>,
    seed: StartSeed,
    work: &mut u64,
    budget: u64,
    candidates: &mut ChainCandidateMap,
) {
    let Some(start_base) = idx.bases.get(seed.base_idx) else {
        return;
    };
    let mut cur_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut cur_conts: BTreeMap<column::Id, i128> = BTreeMap::new();
    for (col, coeff) in start_base.derivation.terms() {
        cur_terms.insert(col, coeff);
        if is_linking_col(env, idx.nonzero_obj, col) {
            cur_conts.insert(col, coeff);
        }
    }
    *work = work.saturating_add(
        u64::try_from(cur_terms.len())
            .unwrap_or(1)
            .div_ceil(4)
            .max(1),
    );
    let mut cur_upper = start_base.derivation.upper();
    let mut cur_rows = start_base.rows.clone();
    let mut cur_val = start_base.validity;
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    visited.insert(seed.eq_idx);
    let mut link_col = seed.link_col;

    loop {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        let Some(occ) = idx.cont_occ.get(&link_col) else {
            break;
        };
        let Some(&next_occ) = occ.iter().find(|o| !visited.contains(&o.eq_idx)) else {
            break;
        };
        if idx.eq_tight.get(next_occ.eq_idx).copied() != Some(RowTightness::Tight) {
            break;
        }
        visited.insert(next_occ.eq_idx);

        let c_cur = cur_conts.get(&link_col).copied().unwrap_or(0);
        if c_cur == 0 || next_occ.coeff_in_upper == 0 {
            break;
        }
        let Some(next_pair) = idx.eq_pairs.get(next_occ.eq_idx) else {
            break;
        };
        let use_upper = (c_cur > 0) != (next_occ.coeff_in_upper > 0);
        let (next_base_idx, c_next) = if use_upper {
            (next_pair.upper_idx, next_occ.coeff_in_upper)
        } else {
            let Some(neg) = next_occ.coeff_in_upper.checked_neg() else {
                break;
            };
            (next_pair.lower_idx, neg)
        };
        let Some(next_base) = idx.bases.get(next_base_idx) else {
            break;
        };
        let Some(joined_val) =
            separate::join_validity(cur_val, next_base.validity, env.scope.lineage)
        else {
            break;
        };

        let g = integer::gcd_u128(c_cur.unsigned_abs(), c_next.unsigned_abs());
        let Ok(g_i128) = i128::try_from(g) else {
            break;
        };
        if g_i128 <= 0 {
            break;
        }
        let Some(f_cur) = c_next.checked_abs().map(|v| v / g_i128) else {
            break;
        };
        let Some(f_next) = c_cur.checked_abs().map(|v| v / g_i128) else {
            break;
        };
        if f_cur <= 0 || f_next <= 0 || f_cur > MAX_STEP_MULT || f_next > MAX_STEP_MULT {
            break;
        }

        if f_cur != 1 {
            *work = work.saturating_add(
                u64::try_from(cur_terms.len().saturating_add(cur_rows.len()))
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1),
            );
            let Some(scaled_upper) = cur_upper.checked_mul(f_cur) else {
                break;
            };
            cur_upper = scaled_upper;
            let mut overflowed = false;
            for v in cur_terms.values_mut() {
                if let Some(nv) = v.checked_mul(f_cur)
                    && nv.saturating_abs() <= MAX_CHAIN_COEFF
                {
                    *v = nv;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
            for v in cur_conts.values_mut() {
                if let Some(nv) = v.checked_mul(f_cur) {
                    *v = nv;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
            for (_, w) in &mut cur_rows {
                if let Some(nw) = w.checked_mul(f_cur) {
                    *w = nw;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
        }

        *work = work.saturating_add(
            u64::try_from(
                next_base
                    .derivation
                    .len()
                    .saturating_add(next_base.rows.len()),
            )
            .unwrap_or(1)
            .div_ceil(4)
            .max(1),
        );
        let Some(next_rhs_scaled) = next_base.derivation.upper().checked_mul(f_next) else {
            break;
        };
        let Some(next_upper) = cur_upper.checked_add(next_rhs_scaled) else {
            break;
        };
        cur_upper = next_upper;

        let mut combine_ok = true;
        for &(rp, w) in &next_base.rows {
            if let Some(nw) = w.checked_mul(f_next) {
                cur_rows.push((rp, nw));
            } else {
                combine_ok = false;
                break;
            }
        }
        if !combine_ok {
            break;
        }
        for (col, coeff) in next_base.derivation.terms() {
            let Some(delta) = coeff.checked_mul(f_next) else {
                combine_ok = false;
                break;
            };
            let Some(next_c) = cur_terms.get(&col).copied().unwrap_or(0).checked_add(delta) else {
                combine_ok = false;
                break;
            };
            if next_c.saturating_abs() > MAX_CHAIN_COEFF {
                combine_ok = false;
                break;
            }
            let is_cont = is_linking_col(env, idx.nonzero_obj, col);
            if next_c == 0 {
                cur_terms.remove(&col);
                if is_cont {
                    cur_conts.remove(&col);
                }
            } else {
                cur_terms.insert(col, next_c);
                if is_cont {
                    cur_conts.insert(col, next_c);
                }
            }
        }
        if !combine_ok || cur_conts.contains_key(&link_col) {
            break;
        }
        cur_val = joined_val;

        if cur_conts.is_empty() {
            let _ = try_record_conservation_base(
                env,
                ChainState {
                    terms: &cur_terms,
                    upper: cur_upper,
                    rows: &cur_rows,
                    validity: cur_val,
                },
                [None, None],
                work,
                candidates,
            );
            break;
        }

        let start_col_opt = seed.endpoint.map(|(c, _, _)| c);
        let mut start_sub: Option<EndpointSub> = None;
        let mut other_conts: Vec<(column::Id, i128)> = Vec::with_capacity(cur_conts.len());
        for (&c, &v) in &cur_conts {
            if Some(c) == start_col_opt
                && let Some((_, side_s, bound_s)) = seed.endpoint
            {
                let sign_ok = (v > 0 && side_s == domain::Side::Lower)
                    || (v < 0 && side_s == domain::Side::Upper);
                if !sign_ok {
                    // Start endpoint re-appeared with an incompatible sign; cannot substitute tightly.
                    return;
                }
                start_sub = Some(EndpointSub {
                    col: c,
                    coeff: v,
                    side: side_s,
                    bound: bound_s,
                });
            } else {
                other_conts.push((c, v));
            }
        }

        match other_conts.as_slice() {
            [] => {
                if start_sub.is_some() {
                    let _ = try_record_conservation_base(
                        env,
                        ChainState {
                            terms: &cur_terms,
                            upper: cur_upper,
                            rows: &cur_rows,
                            validity: cur_val,
                        },
                        [start_sub, None],
                        work,
                        candidates,
                    );
                }
                break;
            }
            [(z_k, c_k)] => {
                if let Some((side_k, bound_k)) = matching_bound_for_coeff(env, *z_k, *c_k) {
                    let end_sub = EndpointSub {
                        col: *z_k,
                        coeff: *c_k,
                        side: side_k,
                        bound: bound_k,
                    };
                    if try_record_conservation_base(
                        env,
                        ChainState {
                            terms: &cur_terms,
                            upper: cur_upper,
                            rows: &cur_rows,
                            validity: cur_val,
                        },
                        [start_sub, Some(end_sub)],
                        work,
                        candidates,
                    ) {
                        break;
                    }
                }
                if idx.cont_occ.get(z_k).is_some_and(|occ| occ.len() == 2) {
                    link_col = *z_k;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
}

fn try_record_conservation_base(
    env: &separate::SeparationEnv<'_>,
    state: ChainState<'_>,
    subs: [Option<EndpointSub>; 2],
    work: &mut u64,
    candidates: &mut ChainCandidateMap,
) -> bool {
    let mut upper = state.upper;
    let mut validity = state.validity;
    let rows = state.rows;
    let cur_terms = state.terms;
    for sub in subs.into_iter().flatten() {
        let Some(delta) = sub.coeff.checked_mul(i128::from(sub.bound)) else {
            return false;
        };
        let Some(next_upper) = upper.checked_sub(delta) else {
            return false;
        };
        upper = next_upper;
        if !separate::column_bound_is_global(env.model.problem, sub.col, sub.side, sub.bound) {
            let Some(joined) =
                separate::join_validity(validity, env.scope.validity, env.scope.lineage)
            else {
                return false;
            };
            validity = joined;
        }
    }

    if i64::try_from(upper).is_err() {
        return false;
    }

    let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(cur_terms.len());
    let mut min_abs = u128::MAX;
    let mut max_abs = 0_u128;
    let mut act = 0.0_f64;

    for (&col, &coeff) in cur_terms {
        if subs.iter().flatten().any(|sub| sub.col == col) {
            continue;
        }
        if coeff == 0 || i64::try_from(coeff).is_err() {
            return false;
        }
        let mag = coeff.unsigned_abs();
        min_abs = min_abs.min(mag);
        max_abs = max_abs.max(mag);
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        act += (coeff as f64) * val;
        terms.push((col, coeff));
    }
    *work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(1).div_ceil(4).max(1));

    if terms.len() < 2 || min_abs == 0 || (max_abs / min_abs) > MAX_CONSERVATION_DYNAMISM {
        return false;
    }
    let slack = ((upper as f64) - act).max(0.0);
    if !slack.is_finite() || slack >= CONSERVATION_SLACK_CAP {
        return false;
    }
    let key = (terms.clone(), upper);
    let Some(deriv) = exact::Derivation::raw_exact(terms, upper) else {
        return false;
    };
    let row_len = rows.len();
    let cand = separate::BaseInequality::new(deriv, rows.to_vec(), validity);
    match candidates.get_mut(&key) {
        Some(existing) => {
            let new_global = matches!(validity.region(), validity::Region::Global);
            let old_global = matches!(existing.2.validity.region(), validity::Region::Global);
            let better = (new_global && !old_global)
                || (new_global == old_global
                    && (slack.total_cmp(&existing.0) == Ordering::Less
                        || (slack.total_cmp(&existing.0) == Ordering::Equal
                            && row_len < existing.1)));
            if better {
                *existing = (slack, row_len, cand);
            }
        }
        None => {
            candidates.insert(key, (slack, row_len, cand));
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::cuts::{cut, exact, mir_aggr, pool, round, scheduler, separate, settings};
    use crate::kernel::{model, structure};
    use crate::policy;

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
                mir_aggr::collect_conservation_chain_bases(&env, &bases, &mut work, 50_000).bases;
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
            let _ = mir_aggr::collect_conservation_chain_bases(&env, &bases, &mut tight_work, 2);
            assert!(tight_work <= 3);

            // CutRound feeds telescoped knapsack into Knapsack/Mir/StrongCg and emits pure-integer cut.
            let ks_pol = policy::CutsPolicy {
                family_bits: (1_u32 << cut::SeparatorSlot::Knapsack.bit())
                    | (1_u32 << cut::SeparatorSlot::Mir.bit())
                    | (1_u32 << cut::SeparatorSlot::StrongCg.bit()),
                ..policy::CutsPolicy::default()
            };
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
            mir_aggr::collect_conservation_chain_bases(&env, &bases, &mut work, 10_000).bases;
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
            mir_aggr::collect_conservation_chain_bases(&env3, &bases3, &mut work3, 10_000).bases;
        assert!(
            blocked.is_empty(),
            "degree-3 linking continuous variable must not telescope: {blocked:?}"
        );
    }

    #[cfg(feature = "vipr")]
    #[test]
    fn vipr_conservation_chain_cuts_pass_checker_across_k_ladder() {
        use milp_format::vipr as format_vipr;

        use crate::cert::{self, basis as cert_basis, dag, leaf as cert_leaf};

        for k in [3_usize, 4, 6] {
            let mut b = builder::Builder::new();
            let xs: Vec<_> = (0..k).map(|_| b.add_binary().expect("x")).collect();
            let cap = 4_i64 * i64::try_from(k - 1).expect("k") + 1;
            let mut zs = Vec::with_capacity(k + 1);
            for _ in 0..=k {
                zs.push(b.add_continuous(0, cap).expect("zk"));
            }
            let weight = 4_i64;
            let max_ones = cap / weight;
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
            // Force sum x_j >= max_ones + 1 so the telescoped StrongCG cut closes infeasibility!
            b.add_linear_domain(
                xs.iter().map(|&x| (x, 1)).collect(),
                domain::Range::AtLeast(max_ones + 1),
                constraint::Origin::Model(constraint::Tag::new(99)),
            )
            .expect("force_infeas");
            let lvl = b
                .add_level(
                    objective::Sense::Maximize,
                    xs.iter().map(|&x| (x, 1)),
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("obj");
            let prob = b.build().expect("prob");
            let st = structure::Structure::new();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);

            let x_val = (cap as f64) / ((k as f64) * (weight as f64));
            let mut point = vec![x_val; k];
            for t in 0..=k {
                point.push((t as f64) * (weight as f64) * x_val);
            }

            let vipr_pol = policy::CutsPolicy {
                family_bits: 1_u32 << cut::SeparatorSlot::StrongCg.bit(),
                ..policy::CutsPolicy::default()
            };
            let mut cut_pool = pool::CutPool::with_capacity(64);
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let out = round::CutRound::new(vipr_pol).run(
                round::CutRoundInput::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), lvl),
                    scheduler::RoundBudget::new(
                        16,
                        512,
                        clock::DetClock::work_units_to_sub_ticks(8_192),
                    ),
                    settings::CutSettings::from_policy(vipr_pol),
                )
                .with_certified(policy::CertifiedMode::Vipr),
                &[],
                None,
                &mut cut_pool,
                &mut det,
            );
            assert!(
                !out.accepted.is_empty(),
                "K={k}: expected certified rank-1 cut in CertifiedMode::Vipr"
            );

            // Verify ProofDag::record_cut accepts every emitted cut AND full VIPR Checker accepts.
            let mut proof_dag = dag::ProofDag::from_problem(&prob, lvl).expect("proof dag");
            let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
            for c in &out.accepted {
                assert!(c.proof().is_rank_one());
                proof_dag
                    .record_cut(c, &active, dag::StepScope::Global)
                    .expect("ProofDag must certify telescoped conservation cut");
            }

            let mip_pol = policy::MipPolicy::default();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut recorder = cert::ViprRecorder::new(&prob, lvl, &mip_pol, 1 << 20).unwrap();
            let r_id = cert::root_node_id();
            let snap = recorder
                .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
                .unwrap();
            let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
            for c in &out.accepted {
                let _ = frag.record_cut(r_id, c).expect("record_cut");
            }
            let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
                &mut frag, &prob, r_id, lvl, &lp_pol, None, &mut det,
            )
            .expect("derive leaf");
            frag.set_leaf_claim(r_id, claim).expect("leaf claim");
            recorder
                .stitch_fragments(vec![frag.finish()])
                .expect("stitch");
            let emitted = recorder.finish_and_emit(None, None, None).expect("emit");
            let text = String::from_utf8(emitted.bytes).expect("utf8");
            assert_eq!(
                format_vipr::checker::Checker::new(&text).check(),
                format_vipr::checker::Verdict::Accepted,
                "K={k}: VIPR checker rejected telescoped conservation cut proof:\n{text}"
            );
        }
    }
}
