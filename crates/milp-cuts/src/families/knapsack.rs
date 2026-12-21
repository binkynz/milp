//! Lifted 0-1 knapsack cover cuts with variable-bound substitution and DP-first lifting.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one
//!   linear programming problems. Operations Research 31(5):803-834.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

pub(super) mod gub;
mod lift;

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use self::lift::lift_cover;
use self::lift::{build_knapsack_cut, dp_insert, dp_up_lift};
use crate::env as separate;
use crate::exact;
use crate::families::knapsack::gub as knapsack_gub;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CoverOrder {
    Density,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixOrder {
    AscendingWeight,
    DescendingRatio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundSense {
    Upper,
    Lower,
}

#[derive(Clone)]
struct VarBound {
    binary: column::Id,
    factor: i128,
    offset: i128,
    validity: validity::Validity,
    rows: Vec<(cp::RowPremise, i128)>,
}

pub(super) struct BinaryKnapsack {
    pub(super) weights: Vec<(structure::BinaryLiteral, i128)>,
    pub(super) capacity: i128,
    pub(super) row_premises: Vec<(cp::RowPremise, i128)>,
    pub(super) bound_premises: Vec<(cp::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

struct CoverPartition<'a> {
    cand: &'a [(structure::BinaryLiteral, i128)],
    f0: &'a [(structure::BinaryLiteral, i128)],
    f1: &'a [(structure::BinaryLiteral, i128)],
}

/// Separates lifted 0-1 knapsack cover inequalities across `bases`.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let mut work = 0_u64;
    let mut cuts = Vec::new();
    let cfg = env.control.settings.knapsack;
    let bound_sub_on = cfg.bound_substitution.is_on();
    let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
    if bound_sub_on && env.vlbs().is_none() {
        let Some(mut built) = crate::vub::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            crate::vub::DerivedWorkMeter::new(env.control.budget, &mut work, env.control.cancel),
        ) else {
            return separate::SeparationResult::cancelled(cuts, work);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                env.control.budget,
                &mut work,
                env.control.cancel,
            )
            .is_none()
        {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(idx) => env.with_derived_vubs(idx),
        None => *env,
    };
    let env = &eff_env;
    if work >= env.control.budget {
        return separate::SeparationResult::completed(cuts, work);
    }
    let constraint_count = env.model.problem.constraints().len();
    // The lookup clears two per-constraint slot tables and sweeps every base once; one op per 8
    // slots or bases, the rate used for other plain sweeps in the separators.
    work = work.saturating_add(
        u64::try_from(
            constraint_count
                .saturating_mul(2)
                .saturating_add(bases.len())
                .div_ceil(8),
        )
        .unwrap_or(u64::MAX),
    );
    let mut base_lookup = separate::SupportBaseLookup::new(constraint_count, bases);

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(0)
                .saturating_mul(4),
        );
        if let Some(knapsack) = extract_knapsack(env, base, bound_sub_on) {
            cuts.extend(separate_knapsack(
                env,
                &mut base_lookup,
                &knapsack,
                &mut work,
            ));
        }
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn is_fixed_col(env: &separate::SeparationEnv<'_>, col: column::Id) -> bool {
    env.relaxation
        .col_sides
        .get(col.slot())
        .is_some_and(|sides| matches!((sides.exact_lower(), sides.exact_upper()), (Some(lo), Some(hi)) if lo == hi))
}

fn extract_knapsack(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bound_sub_on: bool,
) -> Option<BinaryKnapsack> {
    let mut capacity = base.derivation.upper();
    let mut validity =
        separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;
    let mut row_premises = base.rows.clone();
    let mut bound_premises = Vec::new();
    let mut net_bin_coeff: BTreeMap<column::Id, i128> = BTreeMap::new();
    let fix_tol = crate::settings::ppm_to_f64(env.control.settings.knapsack.fix_tol);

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
            bound_premises.push((cp::ColumnPremise::new(col, side, lo), coeff.checked_abs()?));
            continue;
        }
        if info.integrality() == column::Integrality::Integer
            && sides.exact_lower() == Some(0)
            && sides.exact_upper() == Some(1)
        {
            let entry = net_bin_coeff.entry(col).or_insert(0);
            *entry = entry.checked_add(coeff)?;
            continue;
        }

        if bound_sub_on
            && let Some(sub) = select_var_bound(env, col, coeff, *sides, fix_tol)
            && let Some(next_val) =
                separate::join_validity(validity, sub.validity, env.scope.lineage)
            && let Some(delta_bin) = coeff.checked_mul(sub.factor)
            && let Some(delta_rhs) = coeff.checked_mul(sub.offset)
            && let Some(next_cap) = capacity.checked_sub(delta_rhs)
            && let Some(abs_c) = coeff.checked_abs()
            && let Some(next_net) = net_bin_coeff
                .get(&sub.binary)
                .copied()
                .unwrap_or(0)
                .checked_add(delta_bin)
        {
            let mut scaled_rows = Vec::with_capacity(sub.rows.len());
            let mut rows_ok = !env.is_certified_vipr() || !sub.rows.is_empty();
            for &(rp, w) in &sub.rows {
                if let Some(mult) = abs_c.checked_mul(w) {
                    scaled_rows.push((rp, mult));
                } else {
                    rows_ok = false;
                    break;
                }
            }
            if rows_ok {
                validity = next_val;
                capacity = next_cap;
                net_bin_coeff.insert(sub.binary, next_net);
                row_premises.extend(scaled_rows);
                continue;
            }
        }

        // Continuous or general integer variable without usable VUB/VLB: relax to constant bound.
        if coeff > 0 {
            let lo = sides.exact_lower()?;
            capacity = capacity.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            bound_premises.push((cp::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
        } else {
            let hi = sides.exact_upper()?;
            let abs_c = coeff.checked_neg()?;
            capacity = capacity.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
            bound_premises.push((cp::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
        }
    }

    let mut weights = Vec::with_capacity(net_bin_coeff.len());
    for (col, coeff) in net_bin_coeff {
        if coeff == 0 {
            continue;
        }
        if !separate::is_global_binary_column(env.model.problem, col) {
            validity = separate::join_validity(validity, env.scope.validity, env.scope.lineage)?;
        }
        if coeff > 0 {
            weights.push((
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::One),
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
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::Zero),
                abs_c,
            ));
            bound_premises.push((cp::ColumnPremise::new(col, domain::Side::Upper, 1), abs_c));
            separate::push_local_binary_premises(
                env.model.problem,
                col,
                true,
                abs_c,
                &mut bound_premises,
            );
        }
    }

    (weights.len() >= 2 && capacity >= 0).then_some(BinaryKnapsack {
        weights,
        capacity,
        row_premises,
        bound_premises,
        validity,
    })
}

fn select_var_bound(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    sides: exact::BoundSides,
    fix_tol: f64,
) -> Option<VarBound> {
    let sense = if coeff < 0 {
        BoundSense::Upper
    } else if coeff > 0 {
        BoundSense::Lower
    } else {
        return None;
    };
    let const_bound = match sense {
        BoundSense::Upper => sides.exact_upper(),
        BoundSense::Lower => sides.exact_lower(),
    };
    let mut best: Option<(f64, i128, VarBound)> = None;

    let mut consider_candidate = |cand: VarBound| {
        if cand.binary == col
            || cand.factor == 0
            || (env.is_certified_vipr() && cand.rows.is_empty())
        {
            return;
        }
        let lit = structure::BinaryLiteral::new(cand.binary, structure::BinaryPolarity::One);
        let b_lp = separate::literal_value(lit, env.relaxation.point);
        let bound_lp = (cand.factor as f64) * b_lp + (cand.offset as f64);
        if !bound_lp.is_finite() {
            return;
        }
        let extreme = match sense {
            BoundSense::Upper => {
                let low = cand.offset.min(cand.offset.saturating_add(cand.factor));
                if let Some(hi) = const_bound
                    && (bound_lp > (hi as f64) + fix_tol || low >= i128::from(hi))
                {
                    return;
                }
                low
            }
            BoundSense::Lower => {
                let high = cand.offset.max(cand.offset.saturating_add(cand.factor));
                if let Some(lo) = const_bound
                    && (bound_lp < (lo as f64) - fix_tol || high <= i128::from(lo))
                {
                    return;
                }
                high
            }
        };
        let is_better = best
            .as_ref()
            .is_none_or(|(best_lp, best_ext, best_vb)| match sense {
                BoundSense::Upper => match bound_lp.total_cmp(best_lp) {
                    Ordering::Less => true,
                    Ordering::Equal => (extreme, cand.binary) < (*best_ext, best_vb.binary),
                    Ordering::Greater => false,
                },
                BoundSense::Lower => match bound_lp.total_cmp(best_lp) {
                    Ordering::Greater => true,
                    Ordering::Equal => {
                        extreme > *best_ext
                            || (extreme == *best_ext && cand.binary < best_vb.binary)
                    }
                    Ordering::Less => false,
                },
            });
        if is_better {
            best = Some((bound_lp, extreme, cand));
        }
    };

    let table_entries: &[structure::VubEntry] = match sense {
        BoundSense::Upper => env.vubs().entries_of(col),
        BoundSense::Lower => env.vlbs().map_or(&[], |t| t.entries_of(col)),
    };
    for &entry in table_entries {
        if entry.variable != col
            || entry.factor == 0
            || !structure::is_valid_at(entry.validity, env.scope.level, env.scope.lineage)
            || !separate::is_binary_column(
                env.model.problem,
                env.relaxation.col_sides,
                entry.binary,
            )
            || is_fixed_col(env, entry.binary)
        {
            continue;
        }
        let premise = match sense {
            BoundSense::Upper => env.derived_vub_premise(entry),
            BoundSense::Lower => env.derived_vlb_premise(entry),
        };
        let (rows, row_val) = match premise {
            Some((rows, row_val)) if !rows.is_empty() => (rows, row_val),
            _ if !env.is_certified_vipr() => (Vec::new(), entry.validity),
            _ => continue,
        };
        let Some(entry_scope) = separate::join_validity(entry.validity, row_val, env.scope.lineage)
        else {
            continue;
        };
        let scope = if separate::is_global_binary_column(env.model.problem, entry.binary) {
            Some(entry_scope)
        } else {
            separate::join_validity(entry_scope, env.scope.validity, env.scope.lineage)
        };
        if let Some(validity) = scope {
            consider_candidate(VarBound {
                binary: entry.binary,
                factor: entry.factor,
                offset: entry.offset,
                validity,
                rows,
            });
        }
    }

    best.map(|(_, _, vb)| vb)
}

fn consider_knapsack_cut(
    env: &separate::SeparationEnv<'_>,
    fix_tol: f64,
    min_efficacy: f64,
    best: &mut Option<(f64, i128, cut::Cut)>,
    candidate: Option<cut::Cut>,
) {
    let Some(cut) = candidate else {
        return;
    };
    let violation = cut.activity(env.relaxation.point) - (cut.upper() as f64);
    let eff = cut.efficacy(env.relaxation.point);
    if !violation.is_finite() || !eff.is_finite() || eff <= min_efficacy {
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
                >= fix_tol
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
        *best = Some((score, strength, cut));
    }
}

fn separate_knapsack(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack: &BinaryKnapsack,
    work: &mut u64,
) -> Vec<cut::Cut> {
    let cfg = env.control.settings.knapsack;
    let fix_tol = crate::settings::ppm_to_f64(cfg.fix_tol);
    let min_efficacy = cfg.min_efficacy.approximate();
    let max_f1 = cfg.max_f1.as_usize();

    let mut capacity = knapsack.capacity;
    let mut gcd = 0_u128;
    for &(_, w) in &knapsack.weights {
        gcd = integer::gcd_u128(gcd, w.unsigned_abs());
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
        if val < fix_tol {
            f0.push((lit, weight));
        } else if val > 1.0 - fix_tol {
            f1_cand.push((lit, weight));
        } else {
            frac.push((lit, weight));
        }
    }

    let mut best_plain: Option<(f64, i128, cut::Cut)> = None;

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
                if f1.len() < max_f1
                    && w <= res_cap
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
                    let cand_cut = lift_cover(
                        env,
                        knapsack,
                        CoverPartition {
                            cand: &cand,
                            f0: &f0,
                            f1: &f1,
                        },
                        res_cap,
                        order,
                        work,
                    );
                    consider_knapsack_cut(env, fix_tol, min_efficacy, &mut best_plain, cand_cut);
                }
            }
        }
    }

    let mut scaled_weights = Vec::with_capacity(knapsack.weights.len());
    for &(lit, raw_weight) in &knapsack.weights {
        scaled_weights.push((lit, raw_weight / scale));
    }

    let all_cand: Vec<(structure::BinaryLiteral, i128)> = frac.into_iter().chain(f1_cand).collect();
    if !all_cand.is_empty() {
        for order in [CoverOrder::Density, CoverOrder::Value] {
            let cand_cut = lift_cover(
                env,
                knapsack,
                CoverPartition {
                    cand: &all_cand,
                    f0: &f0,
                    f1: &[],
                },
                capacity,
                order,
                work,
            );
            consider_knapsack_cut(env, fix_tol, min_efficacy, &mut best_plain, cand_cut);
        }
    }

    let mut best_gub: Option<(f64, i128, cut::Cut)> = None;
    knapsack_gub::separate_gub_knapsack(
        env,
        base_lookup,
        knapsack,
        &scaled_weights,
        capacity,
        work,
        &mut |cand_cut| consider_knapsack_cut(env, fix_tol, min_efficacy, &mut best_gub, cand_cut),
    );

    match (best_plain, best_gub) {
        (Some((ps, pstr, plain)), Some((gs, gstr, gub))) => {
            if gub.terms() == plain.terms() && gub.upper() == plain.upper() {
                vec![plain]
            } else if gs.total_cmp(&ps) == Ordering::Greater
                || (gs.total_cmp(&ps) == Ordering::Equal && gstr > pstr)
            {
                vec![gub, plain]
            } else {
                vec![plain, gub]
            }
        }
        (Some((_, _, plain)), None) => vec![plain],
        (None, Some((_, _, gub))) => vec![gub],
        (None, None) => Vec::new(),
    }
}
