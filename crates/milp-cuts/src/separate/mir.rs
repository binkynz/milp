//! Complemented mixed-integer rounding (c-MIR) and LP-guided multi-row aggregation.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_core::space::validity;
use milp_lp::structure::{self, tables};

use crate::{cut, exact, separate};

const MAX_DIVISORS: usize = 8;
const MAX_COMPLEMENTS: usize = 8;
const MAX_AGGR_STEPS: usize = 2;
const MAX_AGGR_PARTNERS: usize = 2;
const TIGHT_SLACK: f64 = 1e-4;
const BOUND_DIST_EPS: f64 = 0.05;
const MIN_EFFICACY: f64 = 1e-4;
const MAX_DYNAMISM: u128 = 1_000_000;

#[derive(Clone, Copy, Debug)]
struct MirIntVar {
    col: model_col::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    coeff: i128,
    shift: separate::Shift,
    val: f64,
}

impl MirIntVar {
    fn new(
        col: model_col::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => separate::Shift::nearer(lo, hi, val),
            (Some(lo), None) => separate::Shift::Lower(lo),
            (None, Some(hi)) => separate::Shift::Upper(hi),
            (None, None) => return None,
        };

        Some(Self {
            col,
            lower,
            upper,
            coeff,
            shift,
            val,
        })
    }

    fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    fn interior(&self) -> bool {
        match (self.lower, self.upper) {
            (Some(lo), Some(hi)) => self.val > (lo as f64) + 1e-6 && self.val < (hi as f64) - 1e-6,
            (Some(lo), None) => self.val > (lo as f64) + 1e-6,
            (None, Some(hi)) => self.val < (hi as f64) - 1e-6,
            (None, None) => false,
        }
    }

    fn distance(&self) -> f64 {
        match self.shift {
            separate::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            separate::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
        }
    }

    fn range(&self) -> Option<f64> {
        let lo = self.lower?;
        let hi = self.upper?;
        let span = i128::from(hi) - i128::from(lo);
        (span > 0).then_some(span as f64)
    }

    fn complemented(self) -> Option<Self> {
        let shift = match self.shift {
            separate::Shift::Lower(_) => separate::Shift::Upper(self.upper?),
            separate::Shift::Upper(_) => separate::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}

#[derive(Clone, Copy, Debug)]
enum SlackOrigin {
    Bound {
        col: model_col::Id,
        shift: separate::Shift,
    },
    Vub {
        col: model_col::Id,
        vub: tables::VubEntry,
    },
}

struct RestoredSlack {
    terms: Vec<(model_col::Id, i128)>,
    constant: i128,
    premise: Option<cut::ColumnPremise>,
}

impl SlackOrigin {
    fn restore(self, coeff: i128) -> Option<RestoredSlack> {
        match self {
            Self::Bound { col, shift } => {
                let (v, c) = shift.restore(coeff)?;
                Some(RestoredSlack {
                    terms: vec![(col, v)],
                    constant: c,
                    premise: Some(shift.premise(col)),
                })
            }
            Self::Vub { col, vub } => {
                // s = factor * binary + offset - x >= 0, coeff * s = coeff*factor*y - coeff*x + coeff*offset
                let by = coeff.checked_mul(vub.factor)?;
                let neg_x = coeff.checked_neg()?;
                let constant = coeff.checked_mul(vub.offset)?;
                Some(RestoredSlack {
                    terms: vec![(col, neg_x), (vub.binary, by)],
                    constant,
                    premise: None,
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
struct MirTransformed {
    integers: Vec<MirIntVar>,
    slacks: Vec<(i128, SlackOrigin)>,
    row_premises: Vec<(cut::RowPremise, i128)>,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    upper: i128,
    validity: validity::Validity,
}

impl MirTransformed {
    fn from_base(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        let mut integers: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        let mut slacks = Vec::new();
        let mut row_premises = base.rows.clone();
        let mut col_premises = Vec::new();
        let mut upper = base.derivation.upper();
        let mut validity =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

        for (col, coeff) in base.derivation.terms() {
            let info = env.model.problem.columns().get(col)?;
            let sides = env.relaxation.col_sides.get(col.slot())?;
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);

            let vub_opt = env
                .model
                .structure
                .vubs
                .of(col, env.scope.level, env.scope.lineage)
                .filter(|vub| {
                    structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
                        && separate::is_binary_column(
                            env.model.problem,
                            env.relaxation.col_sides,
                            vub.binary,
                        )
                        && vub.factor > 0
                        && {
                            let y_val = env
                                .relaxation
                                .point
                                .get(vub.binary.slot())
                                .copied()
                                .unwrap_or(0.0);
                            let room = (vub.factor as f64) * y_val + (vub.offset as f64) - val;
                            let bound_room = match (sides.exact_lower(), sides.exact_upper()) {
                                (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
                                (Some(lo), None) => val - (lo as f64),
                                (None, Some(hi)) => (hi as f64) - val,
                                (None, None) => f64::INFINITY,
                            };
                            room >= -1e-6 && room < bound_room
                        }
                });

            if let Some(vub) = vub_opt {
                validity = separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                let abs_coeff = coeff.abs();
                if let Some((vub_rows, row_val)) = separate::find_vub_row_premise(env, bases, *vub)
                {
                    validity = separate::join_validity(validity, row_val, env.scope.lineage)?;
                    for (rp, w) in vub_rows {
                        row_premises.push((rp, abs_coeff.checked_mul(w)?));
                    }
                }
                if !separate::is_global_binary_column(env.model.problem, vub.binary) {
                    let bin_weight = abs_coeff.checked_mul(vub.factor.abs())?;
                    separate::push_local_binary_premises(
                        env.model.problem,
                        vub.binary,
                        false,
                        bin_weight,
                        &mut col_premises,
                    );
                }
                let binary_entry = integers.entry(vub.binary).or_insert(0);
                *binary_entry = binary_entry.checked_add(coeff.checked_mul(vub.factor)?)?;
                upper = upper.checked_sub(coeff.checked_mul(vub.offset)?)?;
                if coeff > 0 {
                    slacks.push((-coeff, SlackOrigin::Vub { col, vub: *vub }));
                }
                continue;
            }

            match info.integrality() {
                model_col::Integrality::Integer => {
                    let entry = integers.entry(col).or_insert(0);
                    *entry = entry.checked_add(coeff)?;
                }
                model_col::Integrality::Continuous => {
                    let shift = match (sides.exact_lower(), sides.exact_upper()) {
                        (Some(lo), Some(hi)) => separate::Shift::nearer(lo, hi, val),
                        (Some(lo), None) => separate::Shift::Lower(lo),
                        (None, Some(hi)) => separate::Shift::Upper(hi),
                        (None, None) => return None,
                    };
                    let (shifted, constant) = shift.apply(coeff)?;
                    upper = upper.checked_sub(constant)?;
                    if shifted < 0 {
                        slacks.push((shifted, SlackOrigin::Bound { col, shift }));
                    } else if shifted > 0 {
                        col_premises.push((shift.premise(col), shifted));
                    }
                }
            }
        }

        let int_vars: Vec<MirIntVar> = integers
            .into_iter()
            .filter(|&(_, c)| c != 0)
            .map(|(col, coeff)| {
                let sides = env.relaxation.col_sides.get(col.slot())?;
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                MirIntVar::new(col, sides.exact_lower(), sides.exact_upper(), coeff, val)
            })
            .collect::<Option<Vec<_>>>()?;

        if int_vars.is_empty() {
            return None;
        }

        Some(Self {
            integers: int_vars,
            slacks,
            row_premises,
            col_premises,
            upper,
            validity,
        })
    }

    fn complemented(&self, target: model_col::Id) -> Option<Self> {
        let mut changed = false;
        let integers = self
            .integers
            .iter()
            .map(|v| {
                if v.col == target {
                    changed = true;
                    v.complemented()
                } else {
                    Some(*v)
                }
            })
            .collect::<Option<Vec<_>>>()?;

        changed.then(|| Self {
            integers,
            slacks: self.slacks.clone(),
            row_premises: self.row_premises.clone(),
            col_premises: self.col_premises.clone(),
            upper: self.upper,
            validity: self.validity,
        })
    }

    fn round(&self, env: &separate::SeparationEnv<'_>, divisor: i128) -> Option<cut::Cut> {
        let mut shifted_terms = Vec::with_capacity(self.integers.len());
        let mut upper = self.upper;
        let mut col_premises = self.col_premises.clone();
        for v in &self.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted_terms.push((v, s_coeff));
        }

        let rounding = exact::MirRounding::new(upper, divisor)?;
        let mut restored_terms = Vec::new();
        let mut final_upper = rounding.rhs()?;
        for (v, s_coeff) in shifted_terms {
            let rounded = rounding.integer_coeff(s_coeff)?;
            let (coeff_x, constant) = v.shift.restore(rounded)?;
            final_upper = final_upper.checked_sub(constant)?;
            if coeff_x != 0 {
                restored_terms.push((v.col, coeff_x));
            }
            let (shift_side, shift_val) = match v.shift {
                separate::Shift::Lower(lo) => (domain::Side::Lower, lo),
                separate::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if rounded != 0 {
                col_premises.push((v.shift.premise(v.col), rounded.abs()));
            } else if s_coeff != 0
                && !separate::column_bound_is_global(
                    env.model.problem,
                    v.col,
                    shift_side,
                    shift_val,
                )
            {
                col_premises.push((v.shift.premise(v.col), s_coeff.abs()));
            }
        }
        for &(s_coeff, origin) in &self.slacks {
            let restored = origin.restore(s_coeff)?;
            final_upper = final_upper.checked_sub(restored.constant)?;
            restored_terms.extend(restored.terms);
            if let Some(premise) = restored.premise {
                col_premises.push((premise, s_coeff.abs()));
            }
        }

        let deriv = exact::Derivation::new(restored_terms, final_upper)?;
        let round_mode = if self.slacks.is_empty() {
            cut::RoundMode::IntegerRounded
        } else {
            cut::RoundMode::Exact
        };
        let proof = cut::CutProof::combined(
            self.validity,
            cut::CombinedProof::new(self.row_premises.clone(), col_premises, divisor, round_mode),
        );
        let cut = deriv.into_cut(
            cut::SeparatorSlot::Mir,
            env.model.problem,
            env.relaxation.col_sides,
            proof,
        )?;
        let dyn_ok = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
        let eff = cut.efficacy(env.relaxation.point);

        (dyn_ok && eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut)
    }
}

/// Separates complemented mixed-integer rounding (c-MIR) cuts over single-row and aggregated bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let mut work = 0_u64;
    let mut cuts = Vec::new();

    // 1. Direct single-row c-MIR.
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
                .saturating_mul(6),
        );
        if let Some(cut) = separate_base(env, bases, base) {
            cuts.push(cut);
        }
        if work >= env.control.budget {
            break;
        }
    }

    // 2. LP-guided continuous-variable aggregation + c-MIR.
    if work < env.control.budget && !env.is_cancelled() {
        let aggregated = collect_aggregated_bases(env, bases, &mut work);
        for base in &aggregated {
            if env.is_cancelled() {
                return separate::SeparationResult::cancelled(cuts, work);
            }
            if work >= env.control.budget {
                break;
            }
            work = work.saturating_add(
                u64::try_from(base.derivation.len())
                    .unwrap_or(0)
                    .saturating_mul(6),
            );
            if let Some(cut) = separate_base(env, bases, base) {
                cuts.push(cut);
            }
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn separate_base(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    base: &separate::BaseInequality,
) -> Option<cut::Cut> {
    let transformed = MirTransformed::from_base(env, bases, base)?;
    let mut divisors: Vec<i128> = transformed
        .integers
        .iter()
        .filter(|v| v.interior())
        .map(|v| v.coeff.abs())
        .filter(|&a| a > 0)
        .collect();
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();

    let (best_divisor, mut best_cut) = divisors
        .into_iter()
        .take(MAX_DIVISORS)
        .flat_map(|d| {
            [1_i128, 2, 4]
                .into_iter()
                .filter_map(move |m| d.checked_mul(m))
        })
        .filter_map(|d| Some((d, transformed.round(env, d)?)))
        .max_by(|l, r| {
            l.1.efficacy(env.relaxation.point)
                .total_cmp(&r.1.efficacy(env.relaxation.point))
                .then_with(|| r.0.cmp(&l.0))
        })?;

    let mut comp_cols: Vec<(model_col::Id, f64)> = transformed
        .integers
        .iter()
        .filter(|v| v.complementable() && v.interior())
        .map(|v| {
            let share = v.range().map_or(0.0, |rng| v.distance() / rng);
            (v.col, share)
        })
        .collect();
    comp_cols.sort_by(|l, r| r.1.total_cmp(&l.1).then_with(|| l.0.cmp(&r.0)));

    let mut current = transformed;
    for (cand_col, _) in comp_cols.into_iter().take(MAX_COMPLEMENTS) {
        if let Some(flipped) = current.complemented(cand_col)
            && let Some(cand_cut) = flipped.round(env, best_divisor)
            && cand_cut.efficacy(env.relaxation.point) > best_cut.efficacy(env.relaxation.point)
        {
            current = flipped;
            best_cut = cand_cut;
        }
    }

    Some(best_cut)
}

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

fn collect_aggregated_bases(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut index: BTreeMap<model_col::Id, PartnerBuckets> = BTreeMap::new();
    let mut seeds: Vec<(bool, f64, usize, usize, usize)> = Vec::new();

    for (base_idx, base) in bases.iter().enumerate() {
        if *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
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
                .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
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
                    .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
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

    let mut aggregated = Vec::new();
    for (_, _, _, _, seed_idx) in seeds {
        if *work >= env.control.budget || env.is_cancelled() {
            break;
        }
        let Some(seed) = bases.get(seed_idx) else {
            continue;
        };
        if let Some(agg) = aggregate_seed(env, seed, bases, &index, work) {
            aggregated.push(agg);
        }
    }

    aggregated
}

fn aggregate_seed(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    bases: &[separate::BaseInequality],
    index: &BTreeMap<model_col::Id, PartnerBuckets>,
    work: &mut u64,
) -> Option<separate::BaseInequality> {
    let mut current = seed.clone();
    let mut used = vec![];
    for _step in 0..MAX_AGGR_STEPS {
        if *work >= env.control.budget {
            break;
        }
        let mut target: Option<(bool, f64, model_col::Id, i128)> = None;
        for (col, coeff) in current.derivation.terms() {
            if !env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Continuous)
            {
                continue;
            }
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            if let Some((is_unbounded, score)) = continuous_penalty(env, col, coeff, val) {
                let replace = target.is_none_or(|(tu, ts, tc, _)| {
                    (is_unbounded && !tu)
                        || (is_unbounded == tu
                            && (score > ts || ((score - ts).abs() <= 1e-12 && col < tc)))
                });
                if replace {
                    target = Some((is_unbounded, score, col, coeff));
                }
            }
        }
        let Some((_, _, col, coeff)) = target else {
            break;
        };
        let bucket = index.get(&col)?;
        let candidates = if coeff >= 0 { &bucket.neg } else { &bucket.pos };
        let mut improved = None;
        for partner in candidates.iter().take(MAX_AGGR_PARTNERS) {
            if used.contains(&partner.base_idx) {
                continue;
            }
            let Some(partner_base) = bases.get(partner.base_idx) else {
                continue;
            };
            let g =
                milp_exact::integer::gcd_u128(coeff.unsigned_abs(), partner.coeff.unsigned_abs());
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
            let Some(joined_val) =
                separate::join_validity(current.validity, partner_base.validity, env.scope.lineage)
            else {
                continue;
            };
            *work = work.saturating_add(u64::try_from(next_deriv.len()).unwrap_or(1));
            let mut next_rows = Vec::with_capacity(current.rows.len() + partner_base.rows.len());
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
            used.push(partner.base_idx);
            improved = Some(separate::BaseInequality {
                derivation: next_deriv,
                rows: next_rows,
                validity: joined_val,
            });
            break;
        }
        let Some(next) = improved else {
            break;
        };
        current = next;
    }

    (!used.is_empty()).then_some(current)
}

fn continuous_penalty(
    env: &separate::SeparationEnv<'_>,
    col: model_col::Id,
    coeff: i128,
    val: f64,
) -> Option<(bool, f64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (lo, hi) = (sides.exact_lower(), sides.exact_upper());
    let has_vub = env
        .model
        .structure
        .vubs
        .of(col, env.scope.level, env.scope.lineage)
        .is_some();
    if lo.is_none() && hi.is_none() && !has_vub {
        return Some((true, 100.0 + (coeff.abs() as f64)));
    }
    let dist_lo = lo.map_or(f64::INFINITY, |l| (val - (l as f64)).max(0.0));
    let dist_hi = hi.map_or(f64::INFINITY, |u| ((u as f64) - val).max(0.0));
    let min_dist = dist_lo.min(dist_hi);
    (min_dist > BOUND_DIST_EPS).then_some((false, min_dist))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_lp::node::view as lp_view;
    use milp_lp::structure::{self, tables};

    use crate::{cut, separate};

    #[test]
    fn mir_attaches_vub_row_premise_and_joins_node_validity() {
        // Base row: 2*y + x <= 2 (coeff > 0 on x -> VUB SlackOrigin::Vub),
        // where x <= 2*y (r0) with global y in [0, 5] integer, locally tightened y in [0, 1],
        // and global x in [-10, 10] continuous, locally tightened x in [0, 10].
        // Wait: use 2*z + x <= 3, z binary global, x <= 2*y (r0, y local [0, 1]).
        let mut pb = builder::Builder::new();
        let y = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let x = pb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let z = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, -2)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = pb
            .add_row(row::Row::at_most(
                vec![(z, 2), (x, 1)],
                3,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x, y, 2, 0, prob.validity()));

        let bin_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let x_sides = lp_view::BoundSides::new(
            domain::Bounds::new(0, 10).unwrap(),
            lp_view::SideAuthority::Exact,
            lp_view::SideAuthority::Exact,
        );
        let col_sides = vec![bin_sides, x_sides, bin_sides];
        let r0_sides = lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 0).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        );
        let r1_sides = lp_view::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 3).unwrap(),
            lp_view::SideAuthority::Steering,
            lp_view::SideAuthority::Exact,
        );
        let row_sides = vec![r0_sides, r1_sides];
        // Fractional point: y=0.5, x=0.5, z=1.25? No: y=0.5, x=0.9 (slack 0.1 < bound_room 0.9), z=1.05? No z in [0,1]: y=0.5, x=0.9, z=1.0.
        // Wait: 2*z + x = 2 + 0.9 <= 3; substituted: 2*z + 2*y <= 3 => div 2 => z + y <= 1, at z=1, y=0.5: 1.5 > 1!
        let point = [0.5_f64, 0.9_f64, 1.0_f64];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 3));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 3));
        let mut scope = separate::SeparationScope::root(node_scope, level::Id::new(0));
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let r1_only: Vec<_> = bases
            .into_iter()
            .filter(|b| {
                b.rows.iter().any(
                    |(p, _)| matches!(p, cut::RowPremise::Problem { row: rid, .. } if *rid == r1),
                )
            })
            .collect();
        let res = separate::mir::separate(&env, &r1_only);
        assert!(!res.cuts.is_empty(), "expected MIR cut using VUB");
        for c in &res.cuts {
            assert_eq!(c.proof().validity(), node_scope);
            let comb = c.proof().as_combined().expect("combined proof");
            assert!(
                comb.rows.iter().any(|(p, _)| {
                    matches!(p, cut::RowPremise::Problem { row: rid, .. } if *rid == r0)
                }),
                "MIR VUB cut must record VUB row premise r0: {:?}",
                comb.rows
            );
            assert!(
                !comb.columns.iter().any(|(p, _)| p.value == i64::MAX),
                "MIR VUB cut must not contain bogus i64::MAX column premise: {:?}",
                comb.columns
            );
            assert!(
                comb.columns
                    .iter()
                    .any(|(p, _)| p.column == y && p.side == domain::Side::Upper && p.value == 1),
                "expected local binary Upper(1) premise on y: {:?}",
                comb.columns
            );
        }
    }
}
