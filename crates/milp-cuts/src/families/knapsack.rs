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
use milp_core::util;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::env as separate;
use crate::exact;
use crate::families::knapsack::gub as knapsack_gub;
use crate::vub;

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

#[derive(Clone)]
struct VarBound {
    binary: column::Id,
    factor: i128,
    offset: i128,
    validity: validity::Validity,
    rows: Vec<(cp::RowPremise, i128)>,
}

/// Binary literal with its positive knapsack weight or cut coefficient.
type Item = (structure::BinaryLiteral, i128);

pub(super) struct BinaryKnapsack {
    pub(super) weights: Vec<Item>,
    pub(super) capacity: i128,
    pub(super) row_premises: Vec<(cp::RowPremise, i128)>,
    pub(super) bound_premises: Vec<(cp::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

#[derive(Clone, Copy)]
struct CoverPartition<'a> {
    cand: &'a [Item],
    f0: &'a [Item],
    f1: &'a [Item],
}

/// Separates lifted 0-1 knapsack cover inequalities across `bases`.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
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
    let mut derived_slot = None;
    let eff_env = if bound_sub_on {
        let Some(attached) = env.ensure_derived_vubs(
            bases,
            vub::ensure::ImplicationSeeding::Skip,
            env.control.budget,
            &mut work,
            &mut derived_slot,
        ) else {
            return separate::SeparationResult::cancelled(cuts, work);
        };
        attached
    } else {
        *env
    };
    let env = &eff_env;
    if work >= env.control.budget {
        return separate::SeparationResult::completed(cuts, work);
    }
    let constraint_count = env.model.problem.constraints().len();
    // The lookup clears two per-constraint slot tables and sweeps every base once; one op per 8
    // slots or bases, the rate used for other plain sweeps in the separators.
    work = work.saturating_add(util::sat_u64(
        constraint_count
            .saturating_mul(2)
            .saturating_add(bases.len())
            .div_ceil(8),
    ));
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

fn extract_knapsack(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bound_sub_on: bool,
) -> Option<BinaryKnapsack> {
    let fix_tol = crate::settings::ppm_to_f64(env.control.settings.knapsack.fix_tol);
    let mut knapsack = BinaryKnapsack {
        weights: Vec::new(),
        capacity: base.derivation.upper(),
        row_premises: base.rows.clone(),
        bound_premises: Vec::new(),
        validity: env.join_scope(base.validity)?,
    };
    let mut net_bin_coeff: BTreeMap<column::Id, i128> = BTreeMap::new();

    for (col, coeff) in base.derivation.terms() {
        let sides = *env.relaxation.col_sides.get(col.slot())?;
        if env.fixed_value(col).is_none() {
            if env.is_binary(col) {
                let entry = net_bin_coeff.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff)?;
                continue;
            }
            if bound_sub_on
                && let Some(bound) = select_var_bound(env, col, coeff, sides, fix_tol)
                && knapsack
                    .substitute(env, coeff, &bound, &mut net_bin_coeff)
                    .is_some()
            {
                continue;
            }
        }
        // A fixed column, or a continuous or general integer one without a usable variable bound.
        knapsack.relax_to_bound(col, coeff, sides)?;
    }

    for (col, coeff) in net_bin_coeff {
        if coeff != 0 {
            knapsack.push_weight(env, col, coeff)?;
        }
    }

    (knapsack.weights.len() >= 2 && knapsack.capacity >= 0).then_some(knapsack)
}

impl BinaryKnapsack {
    /// Replaces a term by its variable bound, leaving the knapsack unchanged on failure.
    fn substitute(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        coeff: i128,
        bound: &VarBound,
        net_bin_coeff: &mut BTreeMap<column::Id, i128>,
    ) -> Option<()> {
        let validity = separate::join_validity(self.validity, bound.validity, env.scope.lineage)?;
        let capacity = self
            .capacity
            .checked_sub(coeff.checked_mul(bound.offset)?)?;
        let net = net_bin_coeff
            .get(&bound.binary)
            .copied()
            .unwrap_or(0)
            .checked_add(coeff.checked_mul(bound.factor)?)?;
        if env.is_certified_vipr() && bound.rows.is_empty() {
            return None;
        }
        let rows = separate::scaled_rows(&bound.rows, coeff.checked_abs()?)?;

        self.validity = validity;
        self.capacity = capacity;
        self.row_premises.extend(rows);
        net_bin_coeff.insert(bound.binary, net);
        Some(())
    }

    /// Moves a term to the right-hand side at the constant bound that minimizes it.
    fn relax_to_bound(
        &mut self,
        col: column::Id,
        coeff: i128,
        sides: exact::BoundSides,
    ) -> Option<()> {
        let (side, bound) = if coeff > 0 {
            (domain::Side::Lower, sides.exact_lower()?)
        } else {
            (domain::Side::Upper, sides.exact_upper()?)
        };
        self.capacity = self
            .capacity
            .checked_sub(coeff.checked_mul(i128::from(bound))?)?;
        self.bound_premises.push((
            cp::ColumnPremise::new(col, side, bound),
            coeff.checked_abs()?,
        ));
        Some(())
    }

    /// Adds a binary column, complementing it when `coeff` is negative.
    fn push_weight(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        col: column::Id,
        coeff: i128,
    ) -> Option<()> {
        self.validity = env.join_scope_unless_binary(self.validity, std::iter::once(col))?;
        let weight = coeff.checked_abs()?;
        let is_neg = coeff < 0;
        let polarity = if is_neg {
            self.capacity = self.capacity.checked_add(weight)?;
            self.bound_premises
                .push((cp::ColumnPremise::new(col, domain::Side::Upper, 1), weight));
            structure::BinaryPolarity::Zero
        } else {
            structure::BinaryPolarity::One
        };
        self.weights
            .push((structure::BinaryLiteral::new(col, polarity), weight));
        separate::push_local_binary_premises(
            env.model.problem,
            col,
            is_neg,
            weight,
            &mut self.bound_premises,
        );
        Some(())
    }
}

fn select_var_bound(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    sides: exact::BoundSides,
    fix_tol: f64,
) -> Option<VarBound> {
    let (side, entries) = match coeff.cmp(&0) {
        Ordering::Less => (domain::Side::Upper, env.vubs().entries_of(col)),
        Ordering::Greater => (
            domain::Side::Lower,
            env.vlbs().map_or(&[][..], |table| table.entries_of(col)),
        ),
        Ordering::Equal => return None,
    };

    let mut best: Option<(f64, i128, VarBound)> = None;
    for &entry in entries {
        if entry.variable != col || entry.binary == col {
            continue;
        }
        let Some((value, extreme)) = rate_var_bound(env, entry, side, sides, fix_tol) else {
            continue;
        };
        let Some(bound) = prove_var_bound(env, entry, side) else {
            continue;
        };
        let is_better = best
            .as_ref()
            .is_none_or(|(best_value, best_extreme, known)| {
                let by_bound = value
                    .total_cmp(best_value)
                    .then_with(|| extreme.cmp(best_extreme));
                match side {
                    domain::Side::Upper => by_bound,
                    domain::Side::Lower => by_bound.reverse(),
                }
                .then_with(|| bound.binary.cmp(&known.binary))
                .is_lt()
            });
        if is_better {
            best = Some((value, extreme, bound));
        }
    }

    best.map(|(_, _, bound)| bound)
}

/// Value of a variable bound at the relaxation point and its loosest value over the binary.
///
/// `None` when the bound is unusable or no better than the constant bound of the column.
fn rate_var_bound(
    env: &separate::SeparationEnv<'_>,
    entry: structure::VubEntry,
    side: domain::Side,
    sides: exact::BoundSides,
    fix_tol: f64,
) -> Option<(f64, i128)> {
    if entry.factor == 0
        || !env.is_active(entry.validity)
        || !env.is_binary(entry.binary)
        || env.fixed_value(entry.binary).is_some()
    {
        return None;
    }
    let value = (entry.factor as f64) * env.relaxation.value(entry.binary) + (entry.offset as f64);
    if !value.is_finite() {
        return None;
    }
    let at_one = entry.offset.saturating_add(entry.factor);
    let (extreme, is_dominated) = match side {
        domain::Side::Upper => {
            let low = entry.offset.min(at_one);
            let dominated = sides
                .exact_upper()
                .is_some_and(|hi| value > (hi as f64) + fix_tol || low >= i128::from(hi));
            (low, dominated)
        }
        domain::Side::Lower => {
            let high = entry.offset.max(at_one);
            let dominated = sides
                .exact_lower()
                .is_some_and(|lo| value < (lo as f64) - fix_tol || high <= i128::from(lo));
            (high, dominated)
        }
    };

    (!is_dominated).then_some((value, extreme))
}

/// Attaches row premises and validity to a variable bound.
fn prove_var_bound(
    env: &separate::SeparationEnv<'_>,
    entry: structure::VubEntry,
    side: domain::Side,
) -> Option<VarBound> {
    let premise = match side {
        domain::Side::Upper => env.derived_vub_premise(entry),
        domain::Side::Lower => env.derived_vlb_premise(entry),
    };
    let (rows, row_validity) = match premise {
        Some((rows, row_validity)) if !rows.is_empty() => (rows, row_validity),
        _ if !env.is_certified_vipr() => (Vec::new(), entry.validity),
        _ => return None,
    };
    let joined = separate::join_validity(entry.validity, row_validity, env.scope.lineage)?;

    Some(VarBound {
        binary: entry.binary,
        factor: entry.factor,
        offset: entry.offset,
        validity: env.join_scope_unless_binary(joined, std::iter::once(entry.binary))?,
        rows,
    })
}

fn consider_knapsack_cut(
    env: &separate::SeparationEnv<'_>,
    fix_tol: f64,
    min_efficacy: f64,
    best: &mut Option<RankedCut>,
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
        .filter(|&&(col, _)| env.relaxation.value(col).abs() >= fix_tol)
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

/// Best cut so far with its score and coefficient mass.
type RankedCut = (f64, i128, cut::Cut);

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

    let gcd = integer::gcd_all_i128(knapsack.weights.iter().map(|&(_, w)| w));
    let scale = i128::try_from(gcd).ok().filter(|&g| g > 1).unwrap_or(1);
    let capacity = knapsack.capacity.div_euclid(scale);
    let weights: Vec<Item> = knapsack
        .weights
        .iter()
        .map(|&(lit, weight)| (lit, weight / scale))
        .collect();

    let mut f0 = Vec::new();
    let mut at_one = Vec::new();
    let mut frac = Vec::new();
    for &item in &weights {
        let value = separate::literal_value(item.0, env.relaxation.point);
        if value < fix_tol {
            f0.push(item);
        } else if value > 1.0 - fix_tol {
            at_one.push(item);
        } else {
            frac.push(item);
        }
    }

    let mut best_plain: Option<RankedCut> = None;
    let mut lift_both = |part: CoverPartition<'_>, capacity: i128, work: &mut u64| {
        for order in [CoverOrder::Density, CoverOrder::Value] {
            let found = lift::lift_cover(env, knapsack, part, capacity, order, work);
            consider_knapsack_cut(env, fix_tol, min_efficacy, &mut best_plain, found);
        }
    };
    if !at_one.is_empty() && !frac.is_empty() {
        let total = frac
            .iter()
            .chain(&at_one)
            .fold(0_i128, |acc, &(_, w)| acc.saturating_add(w));
        for order in [FixOrder::AscendingWeight, FixOrder::DescendingRatio] {
            let point = env.relaxation.point;
            let fixing = Fixing::greedy(point, at_one.clone(), order, (total, capacity), max_f1);
            if fixing.f1.is_empty() {
                continue;
            }
            let cand: Vec<Item> = frac.iter().copied().chain(fixing.released).collect();
            let part = CoverPartition {
                cand: &cand,
                f0: &f0,
                f1: &fixing.f1,
            };
            lift_both(part, fixing.capacity, work);
        }
    }
    let cand: Vec<Item> = frac.into_iter().chain(at_one).collect();
    if !cand.is_empty() {
        let part = CoverPartition {
            cand: &cand,
            f0: &f0,
            f1: &[],
        };
        lift_both(part, capacity, work);
    }

    let mut best_gub: Option<RankedCut> = None;
    knapsack_gub::separate_gub_knapsack(
        env,
        base_lookup,
        knapsack,
        &weights,
        capacity,
        work,
        &mut |found| consider_knapsack_cut(env, fix_tol, min_efficacy, &mut best_gub, found),
    );

    merge_best(best_plain, best_gub)
}

/// Orders the two best cuts by score, dropping the grouped one when both agree.
fn merge_best(plain: Option<RankedCut>, gub: Option<RankedCut>) -> Vec<cut::Cut> {
    let (Some((plain_score, plain_mass, _)), Some((gub_score, gub_mass, _))) = (&plain, &gub)
    else {
        return plain
            .or(gub)
            .map(|(_, _, found)| found)
            .into_iter()
            .collect();
    };
    let gub_first = gub_score
        .total_cmp(plain_score)
        .then_with(|| gub_mass.cmp(plain_mass))
        .is_gt();
    let mut cuts: Vec<cut::Cut> = [plain, gub]
        .into_iter()
        .flatten()
        .map(|(_, _, found)| found)
        .collect();
    cuts.dedup_by(|gub, plain| gub.terms() == plain.terms() && gub.upper() == plain.upper());
    if gub_first && cuts.len() == 2 {
        cuts.reverse();
    }

    cuts
}

/// Items at one that leave the knapsack before covering, with what they leave behind.
struct Fixing {
    f1: Vec<Item>,
    /// Items that have to stay for a cover to exist, or that exceed the limit.
    released: Vec<Item>,
    capacity: i128,
}

impl Fixing {
    /// Fixes `items` in `order` while the rest, of the given total weight, still exceeds the
    /// remaining capacity.
    fn greedy(
        point: &[f64],
        mut items: Vec<Item>,
        order: FixOrder,
        (mut total, mut capacity): (i128, i128),
        max_f1: usize,
    ) -> Self {
        let ratio = |&(lit, weight): &Item| match order {
            FixOrder::AscendingWeight => 0.0,
            FixOrder::DescendingRatio => {
                (1.0 - separate::literal_value(lit, point)).max(0.0) / (weight as f64)
            }
        };
        items.sort_by(|l, r| {
            ratio(r)
                .total_cmp(&ratio(l))
                .then_with(|| l.1.cmp(&r.1))
                .then_with(|| l.0.cmp(&r.0))
        });
        let mut f1 = Vec::new();
        let mut released = Vec::new();
        for item in items {
            let rest = total.saturating_sub(item.1);
            if f1.len() < max_f1
                && item.1 <= capacity
                && let Some(left) = capacity.checked_sub(item.1)
                && rest > left
            {
                f1.push(item);
                capacity = left;
                total = rest;
            } else {
                released.push(item);
            }
        }

        Self {
            f1,
            released,
            capacity,
        }
    }
}
