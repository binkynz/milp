//! Lifted simple generalized flow cover inequalities.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_core::space::validity;
use milp_lp::structure::{self, tables};

use crate::{cut, exact, separate};

const FRACTIONAL_EPS: f64 = 1e-6;
const MIN_EFFICACY: f64 = 1e-3;
const MAX_DYNAMISM: u128 = 1_000_000;
const MAX_BASE_LEN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverMode {
    Joint,
    InflowOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverSeed {
    Fraction,
    Violation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ItemSide {
    Inflow,
    Outflow,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    side: ItemSide,
    index: usize,
    binary: model_col::Id,
    capacity: i128,
    cost: f64,
    ratio: f64,
}

#[derive(Clone, Debug)]
struct FlowGroup {
    binary: model_col::Id,
    terms: Vec<(model_col::Id, i128)>,
    capacity: i128,
    y_star: f64,
    w_star: f64,
}

#[derive(Clone, Copy, Debug)]
struct SlackTerm {
    column: model_col::Id,
    magnitude: i128,
    lower: i64,
}

struct RelaxedFlowRow {
    inflows: Vec<FlowGroup>,
    outflows: Vec<FlowGroup>,
    slacks: Vec<SlackTerm>,
    rhs: i128,
    validity: validity::Validity,
}

impl RelaxedFlowRow {
    fn has_fractional_binary(&self) -> bool {
        self.inflows
            .iter()
            .chain(self.outflows.iter())
            .any(|g| g.y_star > FRACTIONAL_EPS && g.y_star < 1.0 - FRACTIONAL_EPS)
    }
}

struct FlowCover {
    c_plus: BTreeSet<usize>,
    c_minus: BTreeSet<usize>,
    lambda: i128,
}

struct SuperadditiveLifting {
    prefix: Vec<i128>,
    lambda: i128,
}

impl SuperadditiveLifting {
    fn new(mut capacities: Vec<i128>, lambda: i128) -> Option<Self> {
        if lambda <= 0 {
            return None;
        }
        capacities.sort_unstable_by(|l, r| r.cmp(l));
        let mut prefix = Vec::with_capacity(capacities.len().saturating_add(1));
        prefix.push(0_i128);
        let mut total = 0_i128;
        for cap in capacities {
            if cap <= lambda {
                return None;
            }
            total = total.checked_add(cap)?;
            prefix.push(total);
        }

        Some(Self { prefix, lambda })
    }

    fn phi(&self, z: i128) -> Option<i128> {
        if z <= 0 || self.prefix.len() <= 1 {
            return Some(0);
        }
        let idx = self.prefix.partition_point(|sum| *sum <= z);
        let k = idx.checked_sub(1)?;
        let last = self.prefix.len().checked_sub(1)?;
        if k == last {
            let total = *self.prefix.get(last)?;
            let count = i128::try_from(last).ok()?;
            return z
                .checked_sub(total)?
                .checked_add(count.checked_mul(self.lambda)?);
        }
        let next = *self.prefix.get(k.checked_add(1)?)?;
        let ramp_start = next.checked_sub(self.lambda)?;
        let k_i128 = i128::try_from(k).ok()?;
        if z <= ramp_start {
            k_i128.checked_mul(self.lambda)
        } else {
            z.checked_sub(next)?
                .checked_add(k_i128.checked_add(1)?.checked_mul(self.lambda)?)
        }
    }
}

/// Separates lifted simple generalized flow cover cuts over bases carrying variable upper bounds.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 || env.model.structure.vubs.iter().next().is_none() {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let mut work = 0_u64;
    let mut cuts = Vec::new();
    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if base.derivation.len() > MAX_BASE_LEN {
            continue;
        }
        work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        if let Some(cut) = separate_base(env, base) {
            work = work.saturating_add(
                u64::try_from(base.derivation.len())
                    .unwrap_or(0)
                    .saturating_mul(4),
            );
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn separate_base(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Option<cut::Cut> {
    let row = extract_flow_row(env, base)?;
    if row.inflows.is_empty() || !row.has_fractional_binary() {
        return None;
    }

    let mut best: Option<cut::Cut> = None;
    for seed in [CoverSeed::Fraction, CoverSeed::Violation] {
        let joint = separate_cover(env, base, &row, CoverMode::Joint, seed);
        let pure_inflow = if row.rhs > 0 && !row.outflows.is_empty() {
            separate_cover(env, base, &row, CoverMode::InflowOnly, seed)
        } else {
            None
        };
        for cand in [joint, pure_inflow].into_iter().flatten() {
            let better = best.as_ref().is_none_or(|prev| {
                cand.efficacy(env.relaxation.point)
                    .total_cmp(&prev.efficacy(env.relaxation.point))
                    == Ordering::Greater
            });
            if better {
                best = Some(cand);
            }
        }
    }

    best
}

fn extract_flow_row(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Option<RelaxedFlowRow> {
    let shared = count_vub_binaries(env, base);
    let mut inflow_vubs: Vec<(model_col::Id, i128, Option<i128>, tables::VubEntry)> = Vec::new();
    let mut outflow_vubs: Vec<(model_col::Id, i128, Option<i128>, tables::VubEntry)> = Vec::new();
    let mut direct_in: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut direct_out: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut slacks: Vec<SlackTerm> = Vec::new();
    let mut rhs = base.derivation.upper();
    let mut validity = base.validity;

    for (col, coeff) in base.derivation.terms() {
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
        {
            rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            continue;
        }
        let sign = if coeff > 0 {
            TermSign::Positive
        } else {
            TermSign::Negative
        };
        if let Some(vub) = usable_vub(env, col, *sides, sign, &shared) {
            if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary) {
                validity = separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                let cap_override = sides.exact_upper().map(i128::from);
                if coeff > 0 {
                    inflow_vubs.push((col, coeff, cap_override, vub));
                } else {
                    outflow_vubs.push((col, coeff, cap_override, vub));
                }
                continue;
            }
            let b_sides = env.relaxation.col_sides.get(vub.binary.slot())?;
            if b_sides.exact_lower() == Some(0) && b_sides.exact_upper() == Some(0) {
                validity = separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                continue;
            }
            if b_sides.exact_lower() == Some(1) && b_sides.exact_upper() == Some(1) {
                validity = separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                let cap = match sides.exact_upper() {
                    Some(hi) if hi < 0 => return None,
                    Some(0) => continue,
                    Some(hi) => vub.factor.min(i128::from(hi)),
                    None => vub.factor,
                };
                relax_non_vub(
                    col,
                    coeff,
                    0,
                    i64::try_from(cap).ok(),
                    &mut rhs,
                    &mut slacks,
                )?;
                continue;
            }
        }

        if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            if coeff > 0 {
                let entry = direct_in.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            } else {
                let entry = direct_out.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff.checked_neg()?)?;
            }
            continue;
        }

        let lo = sides.exact_lower()?;
        relax_non_vub(col, coeff, lo, sides.exact_upper(), &mut rhs, &mut slacks)?;
    }

    let inflows = build_groups(env, inflow_vubs, direct_in)?;
    let outflows = build_groups(env, outflow_vubs, direct_out)?;

    Some(RelaxedFlowRow {
        inflows,
        outflows,
        slacks,
        rhs,
        validity,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TermSign {
    Negative,
    Positive,
}

fn count_vub_binaries(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> BTreeMap<(model_col::Id, TermSign), usize> {
    let mut counts: BTreeMap<(model_col::Id, TermSign), usize> = BTreeMap::new();
    for (col, coeff) in base.derivation.terms() {
        let sign = if coeff > 0 {
            TermSign::Positive
        } else {
            TermSign::Negative
        };
        if let Some(vub) = env
            .model
            .structure
            .vubs
            .of(col, env.scope.level, env.scope.lineage)
            && structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
        {
            let entry = counts.entry((vub.binary, sign)).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            let entry = counts.entry((col, sign)).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    counts
}

fn usable_vub(
    env: &separate::SeparationEnv<'_>,
    col: model_col::Id,
    sides: milp_lp::node::view::BoundSides,
    sign: TermSign,
    shared: &BTreeMap<(model_col::Id, TermSign), usize>,
) -> Option<tables::VubEntry> {
    let vub = env
        .model
        .structure
        .vubs
        .of(col, env.scope.level, env.scope.lineage)?;
    if !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
        || vub.offset != 0
        || vub.factor <= 0
        || sides.exact_lower() != Some(0)
    {
        return None;
    }
    if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
        let shared_same = shared.get(&(vub.binary, sign)).copied().unwrap_or(0) >= 2;
        if vub.binary == col || !shared_same {
            return None;
        }
    }

    Some(*vub)
}

fn relax_non_vub(
    col: model_col::Id,
    coeff: i128,
    lo: i64,
    hi: Option<i64>,
    rhs: &mut i128,
    slacks: &mut Vec<SlackTerm>,
) -> Option<()> {
    if coeff > 0 {
        *rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
    } else {
        let mag = coeff.checked_neg()?;
        if let Some(upper) = hi {
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(upper))?)?;
        } else {
            // Substitute `x = lo + s` (`s >= 0`): `-mag * x = -mag * lo - mag * s`.
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(lo))?)?;
            slacks.push(SlackTerm {
                column: col,
                magnitude: mag,
                lower: lo,
            });
        }
    }

    Some(())
}

fn build_groups(
    env: &separate::SeparationEnv<'_>,
    vub_flows: Vec<(model_col::Id, i128, Option<i128>, tables::VubEntry)>,
    direct: BTreeMap<model_col::Id, i128>,
) -> Option<Vec<FlowGroup>> {
    let mut merged: BTreeMap<model_col::Id, FlowGroup> = BTreeMap::new();
    for (col, coeff, cap_override, vub) in vub_flows {
        let mag = coeff.abs();
        let cap_x = match cap_override {
            Some(hi) => vub.factor.min(hi).max(0),
            None => vub.factor,
        };
        let term_cap = mag.checked_mul(cap_x)?;
        if term_cap <= 0 {
            continue;
        }
        let x_star = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let y_star = env
            .relaxation
            .point
            .get(vub.binary.slot())
            .copied()
            .unwrap_or(0.0);
        let group = merged.entry(vub.binary).or_insert_with(|| FlowGroup {
            binary: vub.binary,
            terms: Vec::new(),
            capacity: 0,
            y_star,
            w_star: 0.0,
        });
        group.terms.push((col, mag));
        group.capacity = group.capacity.checked_add(term_cap)?;
        group.w_star += (mag as f64) * x_star;
    }

    for (binary, mag) in direct {
        if mag <= 0 {
            continue;
        }
        let y_star = env
            .relaxation
            .point
            .get(binary.slot())
            .copied()
            .unwrap_or(0.0);
        let group = merged.entry(binary).or_insert_with(|| FlowGroup {
            binary,
            terms: Vec::new(),
            capacity: 0,
            y_star,
            w_star: 0.0,
        });
        group.terms.push((binary, mag));
        group.capacity = group.capacity.checked_add(mag)?;
        group.w_star += (mag as f64) * y_star;
    }

    let mut groups: Vec<FlowGroup> = merged.into_values().filter(|g| g.capacity > 0).collect();
    groups.sort_by_key(|g| g.binary);

    Some(groups)
}

fn separate_cover(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    row: &RelaxedFlowRow,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<cut::Cut> {
    let cover = build_cover(row, mode, seed)?;
    let mut l_minus = Vec::new();
    let mut l_minus_minus = Vec::new();
    let lambda_f = cover.lambda as f64;
    for (idx, group) in row.outflows.iter().enumerate() {
        if cover.c_minus.contains(&idx) {
            continue;
        }
        if group.capacity > cover.lambda && group.w_star > lambda_f * group.y_star {
            l_minus.push(idx);
        } else {
            l_minus_minus.push(idx);
        }
    }

    let mut capacities = Vec::new();
    for &idx in &cover.c_plus {
        let group = row.inflows.get(idx)?;
        if group.capacity > cover.lambda {
            capacities.push(group.capacity);
        }
    }
    for &idx in &l_minus {
        let group = row.outflows.get(idx)?;
        capacities.push(group.capacity);
    }

    let lifting = SuperadditiveLifting::new(capacities, cover.lambda)?;
    let mut terms: Vec<(model_col::Id, i128)> = Vec::new();
    let mut upper = row.rhs;
    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        upper = upper.checked_add(group.capacity)?;
    }

    for (idx, group) in row.inflows.iter().enumerate() {
        if cover.c_plus.contains(&idx) {
            terms.extend(group.terms.iter().copied());
            if group.capacity > cover.lambda {
                let bonus = group.capacity.checked_sub(cover.lambda)?;
                terms.push((group.binary, bonus.checked_neg()?));
                upper = upper.checked_sub(bonus)?;
            }
        } else {
            let lifted = lifting.phi(group.capacity)?;
            let alpha = group.capacity.checked_sub(lifted)?;
            if group.w_star - (alpha as f64) * group.y_star > FRACTIONAL_EPS {
                terms.extend(group.terms.iter().copied());
                if alpha != 0 {
                    terms.push((group.binary, alpha.checked_neg()?));
                }
            }
        }
    }

    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        let lifted = lifting.phi(group.capacity)?;
        if lifted > 0 {
            if (lifted as f64) * group.y_star > group.w_star + FRACTIONAL_EPS {
                for &(col, mag) in &group.terms {
                    terms.push((col, mag.checked_neg()?));
                }
            } else {
                terms.push((group.binary, lifted.checked_neg()?));
            }
            upper = upper.checked_sub(lifted)?;
        }
    }

    for &idx in &l_minus {
        let group = row.outflows.get(idx)?;
        terms.push((group.binary, cover.lambda.checked_neg()?));
    }

    for &idx in &l_minus_minus {
        let group = row.outflows.get(idx)?;
        for &(col, mag) in &group.terms {
            terms.push((col, mag.checked_neg()?));
        }
    }

    let mut col_premises = Vec::new();
    for slack in &row.slacks {
        terms.push((slack.column, slack.magnitude.checked_neg()?));
        upper = upper.checked_sub(slack.magnitude.checked_mul(i128::from(slack.lower))?)?;
        col_premises.push((
            cut::ColumnPremise::new(slack.column, domain::Side::Lower, slack.lower),
            slack.magnitude,
        ));
    }

    let deriv = exact::Derivation::new(terms, upper)?;
    let proof = cut::CutProof::combined(
        row.validity,
        cut::CombinedProof::new(base.rows.clone(), col_premises, 1, cut::RoundMode::Exact),
    );
    let cut = deriv.into_cut(
        cut::SeparatorSlot::Flow,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )?;
    let dyn_ok = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut.efficacy(env.relaxation.point);

    (dyn_ok && eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut)
}

fn build_cover(row: &RelaxedFlowRow, mode: CoverMode, seed: CoverSeed) -> Option<FlowCover> {
    let mut items: Vec<Candidate> = row
        .inflows
        .iter()
        .enumerate()
        .map(|(index, group)| {
            let cap_f = group.capacity as f64;
            let y = group.y_star.clamp(0.0, 1.0);
            let cost = match seed {
                CoverSeed::Fraction => 1.0 - y,
                CoverSeed::Violation => {
                    let w_frac = (group.w_star / cap_f).clamp(0.0, 1.0);
                    let vub_slack = (cap_f * y - group.w_star).max(0.0) / cap_f;
                    (1.0 - w_frac) + vub_slack
                }
            };
            Candidate {
                side: ItemSide::Inflow,
                index,
                binary: group.binary,
                capacity: group.capacity,
                cost,
                ratio: cost / cap_f,
            }
        })
        .collect();

    let mut target = row.rhs;
    if mode == CoverMode::Joint {
        for (index, group) in row.outflows.iter().enumerate() {
            target = target.checked_add(group.capacity)?;
            let cap_f = group.capacity as f64;
            let cost = match seed {
                CoverSeed::Fraction => group.y_star.clamp(0.0, 1.0),
                CoverSeed::Violation => (group.w_star / cap_f).clamp(0.0, 1.0),
            };
            items.push(Candidate {
                side: ItemSide::Outflow,
                index,
                binary: group.binary,
                capacity: group.capacity,
                cost,
                ratio: cost / cap_f,
            });
        }
    }

    let side_rank = |s: ItemSide| match s {
        ItemSide::Inflow => 0_u8,
        ItemSide::Outflow => 1_u8,
    };
    items.sort_by(|l, r| {
        l.ratio
            .total_cmp(&r.ratio)
            .then_with(|| r.capacity.cmp(&l.capacity))
            .then_with(|| side_rank(l.side).cmp(&side_rank(r.side)))
            .then_with(|| l.binary.cmp(&r.binary))
    });

    let mut selected = Vec::new();
    let mut weight = 0_i128;
    for item in &items {
        if weight > target {
            break;
        }
        weight = weight.checked_add(item.capacity)?;
        selected.push(*item);
    }
    if weight <= target {
        return None;
    }

    if !selected.iter().any(|item| item.side == ItemSide::Inflow) {
        let best_inflow = items
            .iter()
            .find(|item| item.side == ItemSide::Inflow)
            .copied()?;
        weight = weight.checked_add(best_inflow.capacity)?;
        selected.push(best_inflow);
    }

    let mut lambda = weight.checked_sub(target)?;
    let mut inflow_count = selected
        .iter()
        .filter(|item| item.side == ItemSide::Inflow)
        .count();

    selected.sort_by(|l, r| {
        r.cost
            .total_cmp(&l.cost)
            .then_with(|| r.capacity.cmp(&l.capacity))
            .then_with(|| side_rank(r.side).cmp(&side_rank(l.side)))
            .then_with(|| l.binary.cmp(&r.binary))
    });
    let mut kept = Vec::with_capacity(selected.len());
    for item in selected {
        let removable = item.side == ItemSide::Outflow || inflow_count > 1;
        if removable && lambda > item.capacity {
            lambda = lambda.checked_sub(item.capacity)?;
            if item.side == ItemSide::Inflow {
                inflow_count = inflow_count.saturating_sub(1);
            }
        } else {
            kept.push(item);
        }
    }

    kept.sort_by(|l, r| {
        r.capacity
            .cmp(&l.capacity)
            .then_with(|| r.cost.total_cmp(&l.cost))
            .then_with(|| l.binary.cmp(&r.binary))
    });
    let mut final_kept = Vec::with_capacity(kept.len());
    for item in kept {
        let removable = item.side == ItemSide::Outflow || inflow_count > 1;
        if removable && lambda > item.capacity {
            lambda = lambda.checked_sub(item.capacity)?;
            if item.side == ItemSide::Inflow {
                inflow_count = inflow_count.saturating_sub(1);
            }
        } else {
            final_kept.push(item);
        }
    }

    if lambda <= 0 {
        return None;
    }

    let c_plus: BTreeSet<usize> = final_kept
        .iter()
        .filter(|item| item.side == ItemSide::Inflow)
        .map(|item| item.index)
        .collect();
    let out_excluded: BTreeSet<usize> = final_kept
        .iter()
        .filter(|item| item.side == ItemSide::Outflow)
        .map(|item| item.index)
        .collect();
    let c_minus: BTreeSet<usize> = match mode {
        CoverMode::Joint => (0..row.outflows.len())
            .filter(|idx| !out_excluded.contains(idx))
            .collect(),
        CoverMode::InflowOnly => BTreeSet::new(),
    };

    Some(FlowCover {
        c_plus,
        c_minus,
        lambda,
    })
}
