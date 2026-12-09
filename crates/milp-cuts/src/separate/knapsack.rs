//! Lifted 0-1 knapsack cover cuts with variable-bound substitution and DP-first lifting.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one
//!   linear programming problems. Operations Research 31(5):803-834.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_core::space::validity;
use milp_lp::node::view as lp_view;
use milp_lp::structure::{self, graph};

use crate::{cut, exact, separate};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundSense {
    Upper,
    Lower,
}

#[derive(Clone)]
struct VarBound {
    binary: model_col::Id,
    factor: i128,
    offset: i128,
    validity: validity::Validity,
    rows: Vec<(cut::RowPremise, i128)>,
}

type VubKey = (model_col::Id, model_col::Id, i128, i128);
type CachedVubPremise = Option<(Vec<(cut::RowPremise, i128)>, validity::Validity)>;

struct VarBoundIndex {
    vubs: BTreeMap<model_col::Id, Vec<VarBound>>,
    vlbs: BTreeMap<model_col::Id, Vec<VarBound>>,
    premise_cache: BTreeMap<VubKey, CachedVubPremise>,
}

impl VarBoundIndex {
    fn from_bases(env: &separate::SeparationEnv<'_>, bases: &[separate::BaseInequality]) -> Self {
        let mut vubs: BTreeMap<model_col::Id, Vec<VarBound>> = BTreeMap::new();
        let mut vlbs: BTreeMap<model_col::Id, Vec<VarBound>> = BTreeMap::new();

        for base in bases {
            if base.derivation.len() != 2 {
                continue;
            }
            let mut terms = base.derivation.terms();
            let (Some((c0, a0)), Some((c1, a1)), None) = (terms.next(), terms.next(), terms.next())
            else {
                continue;
            };
            let b0 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0);
            let b1 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1);
            if b0 == b1 {
                continue;
            }
            let (var, a_var, bin, a_bin) = if b1 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            if a_var == 0 || a_bin == 0 || is_fixed_col(env, var) || is_fixed_col(env, bin) {
                continue;
            }
            let Some(abs_var) = a_var.checked_abs() else {
                continue;
            };
            let rhs = base.derivation.upper();
            if a_bin % abs_var != 0 || rhs % abs_var != 0 {
                continue;
            }
            let Some(rows) = separate::scale_vub_rows(&base.rows, abs_var) else {
                continue;
            };
            let scope = if separate::is_global_binary_column(env.model.problem, bin) {
                base.validity
            } else if let Some(joined) =
                separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)
            {
                joined
            } else {
                continue;
            };

            if a_var > 0 {
                if let (Some(factor), Some(offset)) = (
                    a_bin.checked_neg().and_then(|n| n.checked_div(abs_var)),
                    rhs.checked_div(abs_var),
                ) && factor != 0
                {
                    vubs.entry(var).or_default().push(VarBound {
                        binary: bin,
                        factor,
                        offset,
                        validity: scope,
                        rows,
                    });
                }
            } else if let (Some(factor), Some(offset)) = (
                a_bin.checked_div(abs_var),
                rhs.checked_div(abs_var).and_then(i128::checked_neg),
            ) && factor != 0
            {
                vlbs.entry(var).or_default().push(VarBound {
                    binary: bin,
                    factor,
                    offset,
                    validity: scope,
                    rows,
                });
            }
        }

        Self {
            vubs,
            vlbs,
            premise_cache: BTreeMap::new(),
        }
    }

    fn vub_premise(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        vub: structure::tables::VubEntry,
    ) -> Option<&(Vec<(cut::RowPremise, i128)>, validity::Validity)> {
        let key = (vub.variable, vub.binary, vub.factor, vub.offset);

        self.premise_cache
            .entry(key)
            .or_insert_with(|| separate::find_vub_row_premise(env, bases, vub))
            .as_ref()
    }
}

struct BinaryKnapsack {
    weights: Vec<(graph::BinaryLiteral, i128)>,
    capacity: i128,
    row_premises: Vec<(cut::RowPremise, i128)>,
    bound_premises: Vec<(cut::ColumnPremise, i128)>,
    validity: validity::Validity,
}

struct CoverPartition<'a> {
    cand: &'a [(graph::BinaryLiteral, i128)],
    f0: &'a [(graph::BinaryLiteral, i128)],
    f1: &'a [(graph::BinaryLiteral, i128)],
}

/// Separates lifted 0-1 knapsack cover inequalities across `bases`.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    let mut work = 0_u64;
    let mut cuts = Vec::new();
    let cfg = env.control.settings.knapsack;
    let mut var_bounds = if cfg.bound_substitution.is_enabled() {
        Some(VarBoundIndex::from_bases(env, bases))
    } else {
        None
    };
    let mut base_lookup = separate::SupportBaseLookup::new(env.model.problem.rows().len(), bases);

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
        if let Some(knapsack) = extract_knapsack(env, bases, base, var_bounds.as_mut())
            && let Some(cut) = separate_knapsack(env, &mut base_lookup, &knapsack)
        {
            cuts.push(cut);
        }
        if work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn is_fixed_col(env: &separate::SeparationEnv<'_>, col: model_col::Id) -> bool {
    env.relaxation
        .col_sides
        .get(col.slot())
        .is_some_and(|sides| matches!((sides.exact_lower(), sides.exact_upper()), (Some(lo), Some(hi)) if lo == hi))
}

fn extract_knapsack(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    base: &separate::BaseInequality,
    mut var_bounds: Option<&mut VarBoundIndex>,
) -> Option<BinaryKnapsack> {
    let mut capacity = base.derivation.upper();
    let mut validity =
        separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;
    let mut row_premises = base.rows.clone();
    let mut bound_premises = Vec::new();
    let mut net_bin_coeff: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let fix_tol = env.control.settings.knapsack.fix_tol.approximate();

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
            bound_premises.push((cut::ColumnPremise::new(col, side, lo), coeff.checked_abs()?));
            continue;
        }
        if info.integrality() == model_col::Integrality::Integer
            && sides.exact_lower() == Some(0)
            && sides.exact_upper() == Some(1)
        {
            let entry = net_bin_coeff.entry(col).or_insert(0);
            *entry = entry.checked_add(coeff)?;
            continue;
        }

        if let Some(bounds) = var_bounds.as_deref_mut()
            && let Some(sub) = select_var_bound(env, bases, bounds, col, coeff, sides, fix_tol)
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
            let mut rows_ok = !sub.rows.is_empty();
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
            bound_premises.push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
        } else {
            let hi = sides.exact_upper()?;
            let abs_c = coeff.checked_neg()?;
            capacity = capacity.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
            bound_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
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
    bases: &[separate::BaseInequality],
    bounds: &mut VarBoundIndex,
    col: model_col::Id,
    coeff: i128,
    sides: &lp_view::BoundSides,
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
        if cand.binary == col || cand.factor == 0 || cand.rows.is_empty() {
            return;
        }
        let lit = graph::BinaryLiteral::new(cand.binary, graph::LiteralPolarity::Positive);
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

    let list = match sense {
        BoundSense::Upper => bounds.vubs.get(&col),
        BoundSense::Lower => bounds.vlbs.get(&col),
    };
    if let Some(entries) = list {
        for vb in entries {
            consider_candidate(vb.clone());
        }
    }

    if sense == BoundSense::Upper
        && let Some(vub) = env
            .model
            .structure
            .vubs
            .of(col, env.scope.level, env.scope.lineage)
            .copied()
        && vub.variable != col
        && vub.factor != 0
        && separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
        && !is_fixed_col(env, vub.binary)
        && let Some((rows, row_val)) = bounds.vub_premise(env, bases, vub).cloned()
        && let Some(vub_scope) = separate::join_validity(vub.validity, row_val, env.scope.lineage)
    {
        let scope = if separate::is_global_binary_column(env.model.problem, vub.binary) {
            Some(vub_scope)
        } else {
            separate::join_validity(vub_scope, env.scope.validity, env.scope.lineage)
        };
        if let Some(validity) = scope {
            consider_candidate(VarBound {
                binary: vub.binary,
                factor: vub.factor,
                offset: vub.offset,
                validity,
                rows,
            });
        }
    }

    best.map(|(_, _, vb)| vb)
}

fn separate_knapsack(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack: &BinaryKnapsack,
) -> Option<cut::Cut> {
    let cfg = env.control.settings.knapsack;
    let fix_tol = cfg.fix_tol.approximate();
    let min_efficacy = cfg.min_efficacy.approximate();
    let max_f1 = cfg.max_f1.as_usize();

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
        if val < fix_tol {
            f0.push((lit, weight));
        } else if val > 1.0 - fix_tol {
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
                    consider(lift_cover(
                        env,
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

    let mut scaled_weights = Vec::with_capacity(knapsack.weights.len());
    for &(lit, raw_weight) in &knapsack.weights {
        scaled_weights.push((lit, raw_weight / scale));
    }

    let all_cand: Vec<(graph::BinaryLiteral, i128)> = frac.into_iter().chain(f1_cand).collect();
    if !all_cand.is_empty() {
        for order in [CoverOrder::Density, CoverOrder::Value] {
            consider(lift_cover(
                env,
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

    separate_gub_knapsack(
        env,
        base_lookup,
        knapsack,
        &scaled_weights,
        capacity,
        &mut consider,
    );

    best.map(|(_, _, cut)| cut)
}

fn lift_cover(
    env: &separate::SeparationEnv<'_>,
    knapsack: &BinaryKnapsack,
    part: CoverPartition<'_>,
    capacity: i128,
    order: CoverOrder,
) -> Option<cut::Cut> {
    if capacity < 0 {
        return None;
    }
    let cfg = env.control.settings.knapsack;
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
    let sort_desc = |items: &mut [(graph::BinaryLiteral, i128)]| {
        items.sort_by(|left, right| {
            separate::literal_value(right.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(left.0, env.relaxation.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        });
    };
    let mut rem_cand: Vec<(graph::BinaryLiteral, i128)> = cand
        .iter()
        .copied()
        .filter(|(lit, _)| !cover_lits.contains(lit))
        .collect();
    sort_desc(&mut rem_cand);
    let mut f0_sorted = f0.to_vec();
    sort_desc(&mut f0_sorted);

    let mut lifted: Vec<(graph::BinaryLiteral, i128)> =
        minimal.iter().map(|&(lit, _)| (lit, 1_i128)).collect();
    let mut cap_cur = capacity;

    let max_dp_cover = cfg.max_dp_cover.as_usize();
    let max_dp_rhs = cfg.max_dp_rhs.as_usize();
    let max_f1 = cfg.max_f1.as_usize();
    let dp_len = if f1.is_empty() {
        minimal.len()
    } else {
        max_dp_rhs
    };

    if minimal.len() <= max_dp_cover
        && f1.len() <= max_f1
        && (f1.is_empty() || minimal.len() < dp_len)
    {
        let mut dp: Vec<Option<i128>> = vec![None; dp_len];
        if let Some(zero) = dp.first_mut() {
            *zero = Some(0);
        }
        for &(_, w) in &minimal {
            dp_insert(&mut dp, 1, w);
        }
        for (lit, w) in rem_cand.into_iter().chain(f0_sorted) {
            let alpha = dp_up_lift(&dp, rhs, cap_cur, w)?;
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
        for (lit, w) in rem_cand.into_iter().chain(f0_sorted) {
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

    build_knapsack_cut(
        env,
        &knapsack.row_premises,
        &knapsack.bound_premises,
        knapsack.validity,
        lifted,
        rhs,
    )
}

fn build_knapsack_cut(
    env: &separate::SeparationEnv<'_>,
    row_premises: &[(cut::RowPremise, i128)],
    bound_premises: &[(cut::ColumnPremise, i128)],
    base_validity: validity::Validity,
    lifted: Vec<(graph::BinaryLiteral, i128)>,
    rhs: i128,
) -> Option<cut::Cut> {
    let mut restored_terms = Vec::with_capacity(lifted.len());
    let mut final_upper = rhs;
    let mut extra_premises = bound_premises.to_vec();
    let mut joined_validity =
        separate::join_validity(base_validity, env.scope.validity, env.scope.lineage)?;
    for (lit, coeff) in lifted {
        if coeff == 0 {
            continue;
        }
        if !separate::is_global_binary_column(env.model.problem, lit.column) {
            joined_validity =
                separate::join_validity(joined_validity, env.scope.validity, env.scope.lineage)?;
        }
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
    if restored_terms.is_empty() {
        return None;
    }

    let deriv = exact::Derivation::new(restored_terms, final_upper)?;
    let proof = cut::CutProof::combined(
        joined_validity,
        cut::CombinedProof::new(
            row_premises.to_vec(),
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

#[derive(Clone, Debug)]
struct GubGroup {
    items: Vec<(graph::BinaryLiteral, i128)>,
    clique_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GubRepMode {
    MaxLp,
    MaxActiveWeight,
}

fn build_gub_groups(
    env: &separate::SeparationEnv<'_>,
    knapsack_validity: validity::Validity,
    weights: &[(graph::BinaryLiteral, i128)],
) -> Option<Vec<GubGroup>> {
    if weights.len() < 2 || env.model.structure.cliques.records().is_empty() {
        return None;
    }
    let lit_to_idx: BTreeMap<graph::BinaryLiteral, usize> = weights
        .iter()
        .enumerate()
        .map(|(idx, &(lit, _))| (lit, idx))
        .collect();
    let mut cand_cliques: BTreeSet<usize> = BTreeSet::new();
    for &(lit, _) in weights {
        for &cid in env.model.structure.cliques.indices_for_column(lit.column) {
            cand_cliques.insert(cid);
        }
    }
    if cand_cliques.is_empty() {
        return None;
    }

    let mut ranked: Vec<(usize, f64, usize, Vec<usize>)> = Vec::new();
    for cid in cand_cliques {
        let Some(rec) = env.model.structure.cliques.records().get(cid) else {
            continue;
        };
        if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if separate::join_validity(knapsack_validity, rec.validity, env.scope.lineage).is_none() {
            continue;
        }
        let mut overlap = Vec::new();
        let mut lp_sum = 0.0_f64;
        for &member in &rec.members {
            if let Some(&idx) = lit_to_idx.get(&member) {
                overlap.push(idx);
                lp_sum += separate::literal_value(member, env.relaxation.point);
            }
        }
        overlap.sort_unstable();
        overlap.dedup();
        if overlap.len() >= 2 {
            ranked.push((overlap.len(), lp_sum, cid, overlap));
        }
    }
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| r.1.total_cmp(&l.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    let mut assigned = vec![false; weights.len()];
    let mut groups: Vec<GubGroup> = Vec::new();
    for (_, _, cid, overlap) in ranked {
        let mut free_items = Vec::new();
        for idx in overlap {
            if !assigned.get(idx).copied().unwrap_or(true)
                && let Some(&pair) = weights.get(idx)
            {
                free_items.push((idx, pair));
            }
        }
        if free_items.len() >= 2 {
            for (idx, _) in &free_items {
                if let Some(slot) = assigned.get_mut(*idx) {
                    *slot = true;
                }
            }
            groups.push(GubGroup {
                items: free_items.into_iter().map(|(_, p)| p).collect(),
                clique_idx: Some(cid),
            });
        }
    }
    if groups.is_empty() {
        return None;
    }
    for (idx, &pair) in weights.iter().enumerate() {
        if !assigned.get(idx).copied().unwrap_or(true) {
            groups.push(GubGroup {
                items: vec![pair],
                clique_idx: None,
            });
        }
    }

    Some(groups)
}

fn separate_gub_knapsack(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack: &BinaryKnapsack,
    weights: &[(graph::BinaryLiteral, i128)],
    capacity: i128,
    consider: &mut impl FnMut(Option<cut::Cut>),
) {
    if capacity < 0 {
        return;
    }
    let Some(groups) = build_gub_groups(env, knapsack.validity, weights) else {
        return;
    };

    let cfg = env.control.settings.knapsack;
    let fix_tol = cfg.fix_tol.approximate();
    let max_f1 = cfg.max_f1.as_usize();

    let mut multi_groups: Vec<usize> = Vec::new();
    let mut single_f1_cand: Vec<(usize, (graph::BinaryLiteral, i128))> = Vec::new();
    let mut single_frac: Vec<(usize, (graph::BinaryLiteral, i128))> = Vec::new();
    for (g_idx, group) in groups.iter().enumerate() {
        if group.items.len() >= 2 {
            multi_groups.push(g_idx);
        } else if let Some(&(lit, w)) = group.items.first() {
            if separate::literal_value(lit, env.relaxation.point) > 1.0 - fix_tol {
                single_f1_cand.push((g_idx, (lit, w)));
            } else {
                single_frac.push((g_idx, (lit, w)));
            }
        }
    }

    if !single_f1_cand.is_empty() {
        for fix_order in [FixOrder::AscendingWeight, FixOrder::DescendingRatio] {
            let mut f1_sorted = single_f1_cand.clone();
            match fix_order {
                FixOrder::AscendingWeight => {
                    f1_sorted.sort_by(|l, r| l.1.1.cmp(&r.1.1).then_with(|| l.1.0.cmp(&r.1.0)))
                }
                FixOrder::DescendingRatio => f1_sorted.sort_by(|l, r| {
                    let lr = (1.0 - separate::literal_value(l.1.0, env.relaxation.point)).max(0.0)
                        / (l.1.1 as f64);
                    let rr = (1.0 - separate::literal_value(r.1.0, env.relaxation.point)).max(0.0)
                        / (r.1.1 as f64);
                    rr.total_cmp(&lr)
                        .then_with(|| l.1.1.cmp(&r.1.1))
                        .then_with(|| l.1.0.cmp(&r.1.0))
                }),
            }
            let multi_max_sum: i128 = multi_groups
                .iter()
                .filter_map(|&gi| groups.get(gi))
                .map(|g| g.items.iter().map(|&(_, w)| w).max().unwrap_or(0))
                .fold(0_i128, i128::saturating_add);
            let single_sum: i128 = single_frac
                .iter()
                .chain(f1_sorted.iter())
                .fold(0_i128, |acc, &(_, (_, w))| acc.saturating_add(w));
            let mut rem_max_sum = multi_max_sum.saturating_add(single_sum);
            let mut res_cap = capacity;
            let mut f1_items = Vec::new();
            let mut cand_group_indices: Vec<usize> = multi_groups.clone();
            for &(gi, _) in &single_frac {
                cand_group_indices.push(gi);
            }
            for (gi, (lit, w)) in f1_sorted {
                if f1_items.len() < max_f1
                    && w <= res_cap
                    && let Some(next_cap) = res_cap.checked_sub(w)
                    && rem_max_sum.saturating_sub(w) > next_cap
                {
                    f1_items.push((lit, w));
                    res_cap = next_cap;
                    rem_max_sum = rem_max_sum.saturating_sub(w);
                } else {
                    cand_group_indices.push(gi);
                }
            }
            cand_group_indices.sort_unstable();
            if !f1_items.is_empty() {
                for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
                    for cover_order in [CoverOrder::Density, CoverOrder::Value] {
                        consider(lift_gub_cover(
                            env,
                            base_lookup,
                            knapsack,
                            &groups,
                            GubCoverInput {
                                cand_indices: &cand_group_indices,
                                f1: &f1_items,
                                capacity: res_cap,
                                rep_mode,
                                cover_order,
                            },
                        ));
                    }
                }
            }
        }
    }

    let all_group_indices: Vec<usize> = (0..groups.len()).collect();
    for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
        for cover_order in [CoverOrder::Density, CoverOrder::Value] {
            consider(lift_gub_cover(
                env,
                base_lookup,
                knapsack,
                &groups,
                GubCoverInput {
                    cand_indices: &all_group_indices,
                    f1: &[],
                    capacity,
                    rep_mode,
                    cover_order,
                },
            ));
        }
    }
}

struct GubCoverInput<'a> {
    cand_indices: &'a [usize],
    f1: &'a [(graph::BinaryLiteral, i128)],
    capacity: i128,
    rep_mode: GubRepMode,
    cover_order: CoverOrder,
}

#[derive(Clone, Copy)]
struct GubCandidate {
    g_idx: usize,
    rep_pos: usize,
    rep_lit: graph::BinaryLiteral,
    rep_w: i128,
    group_lp: f64,
}

fn lift_gub_cover(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack: &BinaryKnapsack,
    groups: &[GubGroup],
    input: GubCoverInput<'_>,
) -> Option<cut::Cut> {
    if input.capacity < 0 || input.cand_indices.len() < 2 {
        return None;
    }
    let cfg = env.control.settings.knapsack;
    let fix_tol = cfg.fix_tol.approximate();
    let max_dp_cover = cfg.max_dp_cover.as_usize();
    let max_dp_rhs = cfg.max_dp_rhs.as_usize();
    let max_f1 = cfg.max_f1.as_usize();
    if input.f1.len() > max_f1 {
        return None;
    }

    let mut cands: Vec<GubCandidate> = Vec::with_capacity(input.cand_indices.len());
    for &g_idx in input.cand_indices {
        let group = groups.get(g_idx)?;
        if group.items.is_empty() {
            continue;
        }
        let mut group_lp = 0.0_f64;
        let mut best_rep: Option<(bool, f64, i128, usize, graph::BinaryLiteral)> = None;
        for (pos, &(lit, w)) in group.items.iter().enumerate() {
            let lp = separate::literal_value(lit, env.relaxation.point);
            group_lp += lp;
            let active = lp > fix_tol;
            let better = best_rep
                .as_ref()
                .is_none_or(|&(b_act, b_lp, b_w, _, b_lit)| match input.rep_mode {
                    GubRepMode::MaxLp => {
                        lp.total_cmp(&b_lp) == Ordering::Greater
                            || (lp.total_cmp(&b_lp) == Ordering::Equal
                                && (w > b_w || (w == b_w && lit < b_lit)))
                    }
                    GubRepMode::MaxActiveWeight => {
                        (active, w).cmp(&(b_act, b_w)) == Ordering::Greater
                            || (active == b_act
                                && w == b_w
                                && (lp.total_cmp(&b_lp) == Ordering::Greater
                                    || (lp.total_cmp(&b_lp) == Ordering::Equal && lit < b_lit)))
                    }
                });
            if better {
                best_rep = Some((active, lp, w, pos, lit));
            }
        }
        let (_, _, rep_w, rep_pos, rep_lit) = best_rep?;
        cands.push(GubCandidate {
            g_idx,
            rep_pos,
            rep_lit,
            rep_w,
            group_lp,
        });
    }

    match input.cover_order {
        CoverOrder::Density => cands.sort_by(|l, r| {
            let lr = (1.0 - l.group_lp).max(0.0) / (l.rep_w as f64);
            let rr = (1.0 - r.group_lp).max(0.0) / (r.rep_w as f64);
            lr.total_cmp(&rr).then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
        CoverOrder::Value => cands.sort_by(|l, r| {
            r.group_lp
                .total_cmp(&l.group_lp)
                .then_with(|| r.rep_w.cmp(&l.rep_w))
                .then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
    }

    let mut taken: Vec<GubCandidate> = Vec::new();
    let mut taken_sum = 0_i128;
    for cand in cands {
        if taken_sum > input.capacity {
            break;
        }
        taken_sum = taken_sum.checked_add(cand.rep_w)?;
        taken.push(cand);
    }
    if taken_sum <= input.capacity {
        return None;
    }

    taken.sort_by(|l, r| {
        l.group_lp
            .total_cmp(&r.group_lp)
            .then_with(|| r.rep_w.cmp(&l.rep_w))
            .then_with(|| l.rep_lit.cmp(&r.rep_lit))
    });
    let mut total = taken_sum;
    let mut minimal: Vec<GubCandidate> = Vec::with_capacity(taken.len());
    for item in taken {
        let next = total.checked_sub(item.rep_w)?;
        if next > input.capacity {
            total = next;
        } else {
            minimal.push(item);
        }
    }

    if minimal.len() < 2 || minimal.len() > max_dp_cover {
        return None;
    }
    let size = i128::try_from(minimal.len()).ok()?;
    let mut rhs = size.checked_sub(1)?;
    let dp_len = if input.f1.is_empty() {
        minimal.len()
    } else {
        max_dp_rhs
    };
    if !input.f1.is_empty() && minimal.len() >= dp_len {
        return None;
    }
    let dp_len_i128 = i128::try_from(dp_len).ok()?;

    let mut dp: Vec<Option<i128>> = vec![None; dp_len];
    if let Some(zero) = dp.first_mut() {
        *zero = Some(0);
    }
    let mut lifted_map: BTreeMap<usize, Vec<(graph::BinaryLiteral, i128, i128)>> = BTreeMap::new();
    let mut cover_groups: BTreeSet<usize> = BTreeSet::new();
    for &c in &minimal {
        cover_groups.insert(c.g_idx);
        lifted_map.insert(c.g_idx, vec![(c.rep_lit, 1_i128, c.rep_w)]);
        dp_insert(&mut dp, 1, c.rep_w);
    }

    let mut cap_cur = input.capacity;
    let sort_items_desc = |items: &mut [(graph::BinaryLiteral, i128)]| {
        items.sort_by(|l, r| {
            separate::literal_value(r.0, env.relaxation.point)
                .total_cmp(&separate::literal_value(l.0, env.relaxation.point))
                .then_with(|| r.1.cmp(&l.1))
                .then_with(|| l.0.cmp(&r.0))
        });
    };

    // Phase 1: Lift remaining members of each cover GUB group simultaneously excluding its own group.
    let mut cover_with_rem: Vec<(f64, GubCandidate)> = minimal
        .iter()
        .filter_map(|&c| {
            let group = groups.get(c.g_idx)?;
            if group.items.len() <= 1 {
                return None;
            }
            let max_rem_lp = group
                .items
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != c.rep_pos)
                .map(|(_, &(lit, _))| separate::literal_value(lit, env.relaxation.point))
                .fold(0.0_f64, f64::max);
            Some((max_rem_lp, c))
        })
        .collect();
    cover_with_rem.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.g_idx.cmp(&r.1.g_idx)));

    for (_, c) in cover_with_rem {
        let group = groups.get(c.g_idx)?;
        let mut rem_items: Vec<(graph::BinaryLiteral, i128)> = group
            .items
            .iter()
            .enumerate()
            .filter_map(|(pos, &pair)| (pos != c.rep_pos).then_some(pair))
            .collect();
        sort_items_desc(&mut rem_items);

        let mut dp_without_g: Vec<Option<i128>> = vec![None; dp_len];
        if let Some(zero) = dp_without_g.first_mut() {
            *zero = Some(0);
        }
        for (&h_idx, entries) in &lifted_map {
            if h_idx != c.g_idx {
                gub_dp_insert(&mut dp_without_g, entries);
            }
        }

        let mut new_entries = lifted_map.get(&c.g_idx)?.clone();
        for (lit, w) in rem_items {
            let alpha = dp_up_lift(&dp_without_g, rhs, cap_cur, w)?;
            if !input.f1.is_empty() && alpha >= dp_len_i128 {
                return None;
            }
            if alpha > 0 {
                new_entries.push((lit, alpha, w));
            }
        }
        gub_dp_insert(&mut dp_without_g, &new_entries);
        dp = dp_without_g;
        lifted_map.insert(c.g_idx, new_entries);
    }

    // Phase 2: Lift external GUB groups (not in minimal cover) enforcing at-most-one per group.
    let mut external_groups: Vec<(f64, usize)> = input
        .cand_indices
        .iter()
        .copied()
        .filter(|g_idx| !cover_groups.contains(g_idx))
        .filter_map(|g_idx| {
            let group = groups.get(g_idx)?;
            let max_lp = group
                .items
                .iter()
                .map(|&(lit, _)| separate::literal_value(lit, env.relaxation.point))
                .fold(0.0_f64, f64::max);
            Some((max_lp, g_idx))
        })
        .collect();
    external_groups.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    for (_, g_idx) in external_groups {
        let group = groups.get(g_idx)?;
        let mut items = group.items.clone();
        sort_items_desc(&mut items);
        let mut new_entries: Vec<(graph::BinaryLiteral, i128, i128)> = Vec::new();
        for (lit, w) in items {
            let alpha = dp_up_lift(&dp, rhs, cap_cur, w)?;
            if !input.f1.is_empty() && alpha >= dp_len_i128 {
                return None;
            }
            if alpha > 0 {
                new_entries.push((lit, alpha, w));
            }
        }
        if !new_entries.is_empty() {
            gub_dp_insert(&mut dp, &new_entries);
            lifted_map.insert(g_idx, new_entries);
        }
    }

    // Phase 3: Down-lift singleton fixed-at-one variables against exact GUB DP state.
    let mut f1_lifted: Vec<(graph::BinaryLiteral, i128)> = Vec::new();
    for &(lit, w) in input.f1 {
        cap_cur = cap_cur.checked_add(w)?;
        if dp.last().copied().flatten().is_some_and(|dw| dw <= cap_cur) {
            return None;
        }
        let m_max =
            (0..dp_len).rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= cap_cur))?;
        let beta = i128::try_from(m_max).ok()?.saturating_sub(rhs).max(0);
        rhs = rhs.checked_add(beta)?;
        if beta > 0 {
            f1_lifted.push((lit, beta));
            if let Ok(step) = usize::try_from(beta) {
                dp_insert(&mut dp, step, w);
            }
        }
    }

    let mut row_premises = knapsack.row_premises.clone();
    let mut validity = knapsack.validity;
    let mut final_lifted: Vec<(graph::BinaryLiteral, i128)> = Vec::new();
    for (g_idx, entries) in lifted_map {
        let group = groups.get(g_idx)?;
        if entries.len() >= 2
            && let Some(cid) = group.clique_idx
            && let Some(rec) = env.model.structure.cliques.records().get(cid)
        {
            validity = separate::join_validity(validity, rec.validity, env.scope.lineage)?;
            if let Some(sr) = rec.support_row
                && let Some((sr_rows, sr_val)) =
                    base_lookup.row_premises_from_support(env, sr, &rec.members)
            {
                validity = separate::join_validity(validity, sr_val, env.scope.lineage)?;
                row_premises.extend(sr_rows);
            }
        }
        for (lit, alpha, _) in entries {
            final_lifted.push((lit, alpha));
        }
    }
    final_lifted.extend(f1_lifted);

    build_knapsack_cut(
        env,
        &row_premises,
        &knapsack.bound_premises,
        validity,
        final_lifted,
        rhs,
    )
}

fn gub_dp_insert(dp: &mut [Option<i128>], group_entries: &[(graph::BinaryLiteral, i128, i128)]) {
    let mut next = dp.to_vec();
    let mut changed = false;
    for &(_, alpha, weight) in group_entries {
        let Ok(step) = usize::try_from(alpha) else {
            continue;
        };
        if step == 0 || step >= dp.len() {
            continue;
        }
        for k in step..dp.len() {
            if let Some(prev) = dp.get(k - step).copied().flatten()
                && let Some(cand_w) = prev.checked_add(weight)
                && let Some(slot) = next.get_mut(k)
                && slot.is_none_or(|old| cand_w < old)
            {
                *slot = Some(cand_w);
                changed = true;
            }
        }
    }
    if changed {
        dp.copy_from_slice(&next);
    }
}

fn dp_up_lift(dp: &[Option<i128>], rhs: i128, cap_cur: i128, weight: i128) -> Option<i128> {
    if weight > cap_cur {
        return rhs.checked_add(1);
    }
    let rem = cap_cur.checked_sub(weight)?;
    let rhs_usize = usize::try_from(rhs).ok()?;
    let k_max =
        (0..=rhs_usize).rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= rem))?;
    let k_i128 = i128::try_from(k_max).ok()?;

    rhs.checked_sub(k_i128)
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::node::view as lp_view;
    use milp_lp::structure::{self, tables};

    use crate::separate;

    #[test]
    fn extracts_and_cuts_vub_linked_flow_knapsack() {
        let mut pb = builder::Builder::new();
        let y0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x2 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();

        let v0 = pb
            .add_row(row::Row::at_most(
                vec![(x0, 1), (y0, -3)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let v1 = pb
            .add_row(row::Row::at_most(
                vec![(x1, 1), (y1, -3)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let v2 = pb
            .add_row(row::Row::at_most(
                vec![(x2, 1), (y2, -3)],
                0,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
        let demand = pb
            .add_row(row::Row::at_least(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                5,
                row::Origin::Model(row::Tag::new(3)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());

        let mut stores = structure::Structure::new();
        for (x, y) in [(x0, y0), (x1, y1), (x2, y2)] {
            stores
                .vubs
                .insert(tables::VubEntry::new(x, y, 3, 0, prob.validity()));
        }

        let col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 3).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 3).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 3).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];
        let row_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(-100, 0).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-100, 0).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-100, 0).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(5, 100).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Steering,
            ),
        ];
        // Fractional LP point: x0 = 2.0, x1 = 1.5, x2 = 1.5 => y_j = [2/3, 0.5, 0.5], sum(y) = 5/3 < 2.
        let point = vec![2.0 / 3.0, 0.5, 0.5, 2.0, 1.5, 1.5];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = super::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected VUB-linked knapsack cut for demand {v0:?}/{v1:?}/{v2:?}/{demand:?}"
        );

        // Verify cut validity on every binary vector y in {0, 1}^3 with 3*sum(y) >= 5.
        for cut in &res.cuts {
            assert!(cut.efficacy(&point) > 1e-6);
            assert!(!cut.proof().as_combined().unwrap().rows.is_empty());
            for mask in 0_u8..8 {
                let ya = i128::from(mask & 1);
                let yb = i128::from((mask >> 1) & 1);
                let yc = i128::from((mask >> 2) & 1);
                if 3 * (ya + yb + yc) >= 5 {
                    let pt = [ya, yb, yc, 3 * ya, 3 * yb, 3 * yc];
                    assert!(cut.satisfies_exact(&pt));
                }
            }
        }
    }

    #[test]
    fn dp_lifting_with_f1_and_f0_remains_exact() {
        let mut pb = builder::Builder::new();
        let c0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let c1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let c2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let c3 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let c4 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let weights = [5_i128, 5, 4, 3, 2];
        let row = pb
            .add_row(row::Row::at_most(
                vec![(c0, 5), (c1, 5), (c2, 4), (c3, 3), (c4, 2)],
                9,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let stores = structure::Structure::new();
        let col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            );
            5
        ];
        let row_sides = vec![lp_view::BoundSides::new(
            domain::Bounds::new(-100, 9).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        )];
        // Point has y0=1 (f1), y1=0.6, y2=0.25, y3=0 (f0), y4=0 (f0).
        let point = vec![1.0, 0.6, 0.25, 0.0, 0.0];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = super::separate(&env, &bases);
        assert!(!res.cuts.is_empty(), "expected lifted cut for row {row:?}");
        for cut in &res.cuts {
            for mask in 0_u8..32 {
                let pt: Vec<i128> = (0..5).map(|i| i128::from((mask >> i) & 1)).collect();
                let lhs: i128 = weights.iter().zip(&pt).map(|(w, v)| w * v).sum();
                if lhs <= 9 {
                    assert!(
                        cut.satisfies_exact(&pt),
                        "cut {cut:?} violated feasible point {pt:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn gub_partitioned_clique_lifted_cover_cuts_and_stays_exact() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x3 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let weights = [6_i128, 6, 4, 4];

        let clique_row = pb
            .add_row(row::Row::at_most(
                vec![(x0, 1), (x1, 1)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let knap_row = pb
            .add_row(row::Row::at_most(
                vec![(x0, 6), (x1, 6), (x2, 4), (x3, 4)],
                7,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let mut stores = structure::Structure::new();
        stores.cliques.insert(structure::graph::CliqueRecord::new(
            vec![
                structure::graph::BinaryLiteral::new(
                    x0,
                    structure::graph::LiteralPolarity::Positive,
                ),
                structure::graph::BinaryLiteral::new(
                    x1,
                    structure::graph::LiteralPolarity::Positive,
                ),
            ],
            structure::graph::CliqueSense::AtMostOne,
            Some(clique_row),
            prob.validity(),
        ));

        let col_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            );
            4
        ];
        let row_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(-100, 1).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                domain::Bounds::new(-100, 7).unwrap(),
                lp_view::SideAuthority::Steering,
                lp_view::SideAuthority::Exact,
            ),
        ];
        // x0 + x1 <= 1 holds, 6*0.5 + 6*0.5 + 4*0.25 = 7 holds, yet x0 + x1 + x2 + x3 = 1.75 > 1!
        let point = vec![0.5, 0.5, 0.5, 0.25];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let knap_only: Vec<_> = bases
            .into_iter()
            .filter(|b| {
                b.rows
                    .iter()
                    .any(|(p, _)| matches!(p, crate::cut::RowPremise::Problem { row: rid, .. } if *rid == knap_row))
            })
            .collect();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = super::separate(&env, &knap_only);
        assert!(
            !res.cuts.is_empty(),
            "expected GUB-partitioned clique-lifted cover cut"
        );
        for cut in &res.cuts {
            assert!(cut.efficacy(&point) > 1e-4);
            for mask in 0_u8..16 {
                let pt: Vec<i128> = (0..4).map(|i| i128::from((mask >> i) & 1)).collect();
                let lhs: i128 = weights.iter().zip(&pt).map(|(w, v)| w * v).sum();
                let gub_ok =
                    pt.first().copied().unwrap_or(0) + pt.get(1).copied().unwrap_or(0) <= 1;
                if lhs <= 7 && gub_ok {
                    assert!(
                        cut.satisfies_exact(&pt),
                        "GUB knapsack cut {cut:?} violated feasible {pt:?}"
                    );
                }
            }
        }
    }
}
