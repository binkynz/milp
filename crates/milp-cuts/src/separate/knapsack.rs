//! Lifted 0-1 knapsack cover cuts with exact dynamic-programming up-lifting and down-lifting.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one
//!   linear programming problems. Operations Research 31(5):803-834.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_lp::structure::graph;

use crate::{cut, exact, separate};

const FIX_TOL: f64 = 1e-6;
const MIN_EFFICACY: f64 = 1e-6;
const MAX_DP_COVER: usize = 256;
const MAX_DP_RHS: usize = 512;
const MAX_F1: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverOrder {
    Density,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixOrder {
    AscendingWeight,
    DescendingRatio,
}

struct BinaryKnapsack {
    weights: Vec<(graph::BinaryLiteral, i128)>,
    capacity: i128,
    bound_premises: Vec<(cut::ColumnPremise, i128)>,
}

/// Separates lifted 0-1 knapsack cover inequalities across `bases`.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    let mut work = 0_u64;
    let mut cuts = Vec::new();
    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if !cuts.is_empty() && work >= env.control.budget {
            break;
        }
        work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(0)
                .saturating_mul(4),
        );
        if let Some(knapsack) = extract_knapsack(env, base)
            && let Some(cut) = separate_knapsack(env, base, &knapsack)
        {
            cuts.push(cut);
        }
        if work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn extract_knapsack(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Option<BinaryKnapsack> {
    let mut capacity = base.derivation.upper();
    let mut weights = Vec::new();
    let mut bound_premises = Vec::new();

    for (col, coeff) in base.derivation.terms() {
        let info = env.model.problem.columns().get(col)?;
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
        {
            capacity = capacity.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            let side = if coeff > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            bound_premises.push((cut::ColumnPremise::new(col, side, lo), coeff.abs()));
            continue;
        }
        if info.integrality() == model_col::Integrality::Integer
            && sides.exact_lower() == Some(0)
            && sides.exact_upper() == Some(1)
        {
            if coeff > 0 {
                weights.push((
                    graph::BinaryLiteral::new(col, graph::LiteralPolarity::Positive),
                    coeff,
                ));
                separate::push_local_binary_premises(
                    env.model.problem,
                    col,
                    false,
                    coeff,
                    &mut bound_premises,
                );
            } else {
                let abs_c = coeff.checked_neg()?;
                capacity = capacity.checked_add(abs_c)?;
                weights.push((
                    graph::BinaryLiteral::new(col, graph::LiteralPolarity::Negative),
                    abs_c,
                ));
                bound_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, 1), abs_c));
                separate::push_local_binary_premises(
                    env.model.problem,
                    col,
                    true,
                    abs_c,
                    &mut bound_premises,
                );
            }
            continue;
        }
        // Continuous or general integer variable: relax using exact worst-case bound.
        if coeff > 0 {
            let lo = sides.exact_lower()?;
            capacity = capacity.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            bound_premises.push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
        } else {
            let hi = sides.exact_upper()?;
            let abs_c = coeff.checked_neg()?;
            capacity = capacity.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
            bound_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
        }
    }

    (weights.len() >= 2 && capacity >= 0).then_some(BinaryKnapsack {
        weights,
        capacity,
        bound_premises,
    })
}

fn separate_knapsack(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    knapsack: &BinaryKnapsack,
) -> Option<cut::Cut> {
    let mut capacity = knapsack.capacity;
    let mut gcd = 0_u128;
    for &(_, w) in &knapsack.weights {
        gcd = milp_exact::integer::gcd_u128(gcd, w.unsigned_abs());
    }
    let scale = i128::try_from(gcd).ok().filter(|&g| g > 1).unwrap_or(1);
    if scale > 1 {
        capacity = capacity.div_euclid(scale);
    }

    let mut f0 = Vec::new();
    let mut f1_cand = Vec::new();
    let mut frac = Vec::new();
    for &(lit, raw_weight) in &knapsack.weights {
        let weight = raw_weight / scale;
        let val = separate::literal_value(lit, env.relaxation.point);
        if val < FIX_TOL {
            f0.push((lit, weight));
        } else if val > 1.0 - FIX_TOL {
            f1_cand.push((lit, weight));
        } else {
            frac.push((lit, weight));
        }
    }

    let mut best: Option<(f64, i128, cut::Cut)> = None;
    let mut consider = |candidate: Option<cut::Cut>| {
        let Some(cut) = candidate else {
            return;
        };
        let violation = cut.activity(env.relaxation.point) - (cut.upper() as f64);
        let eff = cut.efficacy(env.relaxation.point);
        if !violation.is_finite() || !eff.is_finite() || eff <= MIN_EFFICACY {
            return;
        }
        let active_norm = cut
            .terms()
            .iter()
            .filter(|&&(col, _)| {
                env.relaxation
                    .point
                    .get(col.slot())
                    .copied()
                    .unwrap_or(0.0)
                    .abs()
                    >= FIX_TOL
            })
            .map(|&(_, coeff)| (coeff as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let score = violation / active_norm;
        let strength: i128 = cut.terms().iter().fold(0_i128, |acc, &(_, c)| {
            acc.saturating_add(i128::from(c).abs())
        });
        let better = best.as_ref().is_none_or(|(best_score, best_strength, _)| {
            match score.total_cmp(best_score) {
                Ordering::Greater => true,
                Ordering::Equal => strength > *best_strength,
                Ordering::Less => false,
            }
        });
        if better {
            best = Some((score, strength, cut));
        }
    };

    if !f1_cand.is_empty() && !frac.is_empty() {
        for fix_order in [FixOrder::AscendingWeight, FixOrder::DescendingRatio] {
            let mut f1_sorted = f1_cand.clone();
            match fix_order {
                FixOrder::AscendingWeight => f1_sorted
                    .sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0))),
                FixOrder::DescendingRatio => f1_sorted.sort_by(|left, right| {
                    let lr = (1.0 - separate::literal_value(left.0, env.relaxation.point)).max(0.0)
                        / (left.1 as f64);
                    let rr = (1.0 - separate::literal_value(right.0, env.relaxation.point))
                        .max(0.0)
                        / (right.1 as f64);
                    rr.total_cmp(&lr)
                        .then_with(|| left.1.cmp(&right.1))
                        .then_with(|| left.0.cmp(&right.0))
                }),
            }
            let mut rem_sum: i128 = frac
                .iter()
                .chain(f1_sorted.iter())
                .fold(0_i128, |acc, &(_, w)| acc.saturating_add(w));
            let mut res_cap = capacity;
            let mut f1 = Vec::new();
            let mut cand = frac.clone();
            for (lit, w) in f1_sorted {
                if f1.len() < MAX_F1
                    && w < res_cap
                    && let Some(next_cap) = res_cap.checked_sub(w)
                    && rem_sum.saturating_sub(w) > next_cap
                {
                    f1.push((lit, w));
                    res_cap = next_cap;
                    rem_sum = rem_sum.saturating_sub(w);
                } else {
                    cand.push((lit, w));
                }
            }
            if !f1.is_empty() {
                for order in [CoverOrder::Density, CoverOrder::Value] {
                    consider(lift_cover(
                        env,
                        base,
                        knapsack,
                        CoverPartition {
                            cand: &cand,
                            f0: &f0,
                            f1: &f1,
                        },
                        res_cap,
                        order,
                    ));
                }
            }
        }
    }

    let all_cand: Vec<(graph::BinaryLiteral, i128)> = frac.into_iter().chain(f1_cand).collect();
    if !all_cand.is_empty() {
        for order in [CoverOrder::Density, CoverOrder::Value] {
            consider(lift_cover(
                env,
                base,
                knapsack,
                CoverPartition {
                    cand: &all_cand,
                    f0: &f0,
                    f1: &[],
                },
                capacity,
                order,
            ));
        }
    }

    best.map(|(_, _, cut)| cut)
}

struct CoverPartition<'a> {
    cand: &'a [(graph::BinaryLiteral, i128)],
    f0: &'a [(graph::BinaryLiteral, i128)],
    f1: &'a [(graph::BinaryLiteral, i128)],
}

fn lift_cover(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    knapsack: &BinaryKnapsack,
    part: CoverPartition<'_>,
    capacity: i128,
    order: CoverOrder,
) -> Option<cut::Cut> {
    if capacity < 0 {
        return None;
    }
    let CoverPartition { cand, f0, f1 } = part;
    let mut ordered = cand.to_vec();
    match order {
        CoverOrder::Density => ordered.sort_by(|left, right| {
            let lr =
                (1.0 - separate::literal_value(left.0, env.relaxation.point)) / (left.1 as f64);
            let rr =
                (1.0 - separate::literal_value(right.0, env.relaxation.point)) / (right.1 as f64);
            lr.total_cmp(&rr).then_with(|| left.0.cmp(&right.0))
        }),
        CoverOrder::Value => ordered.sort_by(|left, right| {
            separate::literal_value(right.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(left.0, env.relaxation.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        }),
    }

    let taken: Vec<(graph::BinaryLiteral, i128)> = ordered
        .into_iter()
        .scan(0_i128, |weight, item| {
            let before = *weight;
            *weight = weight.saturating_add(item.1);
            (before <= capacity).then_some(item)
        })
        .collect();
    let taken_sum = taken
        .iter()
        .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
    if taken_sum <= capacity {
        return None;
    }

    let minimal = minimal_cover(env.relaxation.point, taken, capacity)?;
    let size = i128::try_from(minimal.len()).ok()?;
    let mut rhs = size.checked_sub(1)?;
    let cover_lits: BTreeSet<graph::BinaryLiteral> = minimal.iter().map(|&(lit, _)| lit).collect();
    let mut up_items: Vec<(graph::BinaryLiteral, i128)> = cand
        .iter()
        .copied()
        .filter(|(lit, _)| !cover_lits.contains(lit))
        .chain(f0.iter().copied())
        .collect();
    up_items.sort_by(|left, right| {
        separate::literal_value(right.0, env.relaxation.point)
            .total_cmp(&separate::literal_value(left.0, env.relaxation.point))
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.0.cmp(&right.0))
    });

    let mut lifted: Vec<(graph::BinaryLiteral, i128)> =
        minimal.iter().map(|&(lit, _)| (lit, 1_i128)).collect();
    let mut cap_cur = capacity;

    if minimal.len() <= MAX_DP_COVER && f1.len() <= MAX_F1 {
        let dp_len = if f1.is_empty() {
            minimal.len()
        } else {
            MAX_DP_RHS
        };
        let mut dp: Vec<Option<i128>> = vec![None; dp_len];
        if let Some(zero) = dp.first_mut() {
            *zero = Some(0);
        }
        for &(_, w) in &minimal {
            dp_insert(&mut dp, 1, w);
        }
        for (lit, w) in up_items {
            let alpha = if w > cap_cur {
                rhs.checked_add(1)?
            } else {
                let rem = cap_cur.checked_sub(w)?;
                let rhs_usize = usize::try_from(rhs).ok()?;
                let k_max = (0..=rhs_usize)
                    .rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= rem))?;
                rhs.checked_sub(i128::try_from(k_max).ok()?)?
            };
            if alpha > 0 {
                lifted.push((lit, alpha));
                if let Ok(step) = usize::try_from(alpha) {
                    dp_insert(&mut dp, step, w);
                }
            }
        }
        for &(lit, w) in f1 {
            cap_cur = cap_cur.checked_add(w)?;
            if dp.last().copied().flatten().is_some_and(|dw| dw <= cap_cur) {
                return None;
            }
            let m_max = (0..dp_len)
                .rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= cap_cur))?;
            let beta = i128::try_from(m_max).ok()?.saturating_sub(rhs).max(0);
            rhs = rhs.checked_add(beta)?;
            if beta > 0 {
                lifted.push((lit, beta));
                if let Ok(step) = usize::try_from(beta) {
                    dp_insert(&mut dp, step, w);
                }
            }
        }
    } else {
        if !f1.is_empty() {
            return None;
        }
        let mut largest: Vec<i128> = minimal.iter().map(|&(_, weight)| weight).collect();
        largest.sort_unstable_by(|left, right| right.cmp(left));
        let prefix: Vec<i128> = largest
            .iter()
            .scan(0_i128, |sum, weight| {
                *sum = sum.saturating_add(*weight);
                Some(*sum)
            })
            .collect();
        for (lit, w) in up_items {
            let alpha = if w > capacity {
                rhs.checked_add(1)?
            } else {
                let reached = prefix.iter().take_while(|sum| **sum <= w).count();
                i128::try_from(reached).ok()?.min(rhs)
            };
            if alpha > 0 {
                lifted.push((lit, alpha));
            }
        }
    }

    let mut restored_terms = Vec::with_capacity(lifted.len());
    let mut final_upper = rhs;
    let mut extra_premises = knapsack.bound_premises.clone();
    for (lit, coeff) in lifted {
        let (term, constant) = separate::literal_restore(lit, coeff)?;
        final_upper = final_upper.checked_sub(constant)?;
        let is_neg = lit.polarity == graph::LiteralPolarity::Negative;
        if is_neg {
            extra_premises.push((
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                coeff,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            lit.column,
            is_neg,
            coeff,
            &mut extra_premises,
        );
        restored_terms.push(term);
    }

    let joined_validity =
        separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;
    let deriv = exact::Derivation::new(restored_terms, final_upper)?;
    let proof = cut::CutProof::combined(
        joined_validity,
        cut::CombinedProof::new(
            base.rows.clone(),
            extra_premises,
            1,
            cut::RoundMode::IntegerRounded,
        ),
    );

    deriv.into_cut(
        cut::SeparatorSlot::Knapsack,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )
}

fn dp_insert(dp: &mut [Option<i128>], step: usize, weight: i128) {
    if step == 0 || step >= dp.len() {
        return;
    }
    for k in (step..dp.len()).rev() {
        if let Some(prev) = dp.get(k - step).copied().flatten()
            && let Some(cand_w) = prev.checked_add(weight)
            && let Some(slot) = dp.get_mut(k)
            && slot.is_none_or(|old| cand_w < old)
        {
            *slot = Some(cand_w);
        }
    }
}

fn minimal_cover(
    point: &[f64],
    mut cover: Vec<(graph::BinaryLiteral, i128)>,
    capacity: i128,
) -> Option<Vec<(graph::BinaryLiteral, i128)>> {
    cover.sort_by(|left, right| {
        separate::literal_value(left.0, point)
            .total_cmp(&separate::literal_value(right.0, point))
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut total: i128 = cover
        .iter()
        .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
    let mut kept = Vec::with_capacity(cover.len());
    for item in cover {
        let next = total.checked_sub(item.1)?;
        if next > capacity {
            total = next;
        } else {
            kept.push(item);
        }
    }

    Some(kept)
}
