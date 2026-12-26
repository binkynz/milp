//! Lifted simple generalized flow cover inequalities with superadditive lifting.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

pub(super) mod extract;
pub(super) mod vub;

use std::cmp::Ordering;
use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::structure;
use milp_model::kernel::{cut, cut_proof};

use crate::env as separate;
use crate::exact;
use crate::families::flow::extract as flow_extract;
use crate::families::flow::extract::split;
use crate::families::flow::vub as flow_vub;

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
    literal: structure::BinaryLiteral,
    cover_weight: i128,
    cost: f64,
    ratio: f64,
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

/// Lifting of literals outside the cover.
enum Lifting {
    Superadditive(SuperadditiveLifting),
    /// Never above the superadditive function, and provable by one split.
    Rounding(split::Rounding),
}

impl Lifting {
    fn phi(&self, z: i128) -> Option<i128> {
        match self {
            Self::Superadditive(lifting) => lifting.phi(z),
            Self::Rounding(_) if z <= 0 => Some(0),
            Self::Rounding(rounding) => rounding.phi(z),
        }
    }
}

/// Separates lifted simple generalized flow cover cuts over bases carrying variable upper or
/// lower bounds.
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
    let Some(bounds_index) = flow_vub::VarBoundsIndex::build(env, bases, &mut work) else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };
    if bounds_index.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let max_base_len = env.control.settings.flow.max_base_len.as_usize();
    let mut cuts = Vec::new();
    let mut short_skipped = 0_usize;
    let mut shared = flow_extract::SharedLiterals::default();
    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        let len = base.derivation.len();
        if len < 2 || len > max_base_len {
            short_skipped = short_skipped.saturating_add(1);
            if short_skipped.is_multiple_of(32) {
                work = work.saturating_add(1);
            }
            continue;
        }
        if len == 2 {
            let mut it = base.derivation.terms();
            if let (Some((c0, _)), Some((c1, _))) = (it.next(), it.next()) {
                let b0 =
                    separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0);
                let b1 =
                    separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1);
                let is_self_vub_only = match (b0, b1) {
                    (true, false) => bounds_index
                        .links(c1)
                        .iter()
                        .all(|link| link.literal.column == c0),
                    (false, true) => bounds_index
                        .links(c0)
                        .iter()
                        .all(|link| link.literal.column == c1),
                    (true, true) => {
                        bounds_index.links(c0).is_empty() && bounds_index.links(c1).is_empty()
                    }
                    (false, false) => false,
                };
                if is_self_vub_only {
                    short_skipped = short_skipped.saturating_add(1);
                    if short_skipped.is_multiple_of(32) {
                        work = work.saturating_add(1);
                    }
                    continue;
                }
            }
        }
        work = work.saturating_add(u64::try_from(len).unwrap_or(0));
        if let Some(cut) = separate_base(env, base, &bounds_index, &mut shared, &mut work) {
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
    bounds_index: &flow_vub::VarBoundsIndex,
    shared: &mut flow_extract::SharedLiterals,
    work: &mut u64,
) -> Option<cut::Cut> {
    let row = flow_extract::extract_flow_row(env, base, bounds_index, shared)?;
    let frac_tol = crate::settings::ppm_to_f64(env.control.settings.flow.fractional_tol);
    if row.inflows.is_empty() || !row.has_fractional_binary(frac_tol) {
        return None;
    }

    let mut best: Option<(cut::Cut, f64)> = None;
    for seed in [CoverSeed::Fraction, CoverSeed::Violation] {
        let joint = separate_cover(env, base, &row, CoverMode::Joint, seed, work);
        let pure_inflow = if row.rhs > 0 && !row.outflows.is_empty() {
            separate_cover(env, base, &row, CoverMode::InflowOnly, seed, work)
        } else {
            None
        };
        for cand in [joint, pure_inflow].into_iter().flatten() {
            let cand_eff = cand.efficacy(env.relaxation.point);
            let better = best
                .as_ref()
                .is_none_or(|(_, prev_eff)| cand_eff.total_cmp(prev_eff) == Ordering::Greater);
            if better {
                best = Some((cand, cand_eff));
            }
        }
    }

    best.map(|(found, _)| found)
}

fn separate_cover(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    row: &flow_extract::RelaxedFlowRow<'_>,
    mode: CoverMode,
    seed: CoverSeed,
    work: &mut u64,
) -> Option<cut::Cut> {
    let frac_tol = crate::settings::ppm_to_f64(env.control.settings.flow.fractional_tol);
    let min_eff = env.control.settings.flow.min_efficacy.approximate();
    let max_dyn = u128::from(env.control.settings.flow.max_dynamism);

    let cover = build_cover(row, mode, seed)?;
    let mut l_minus = Vec::new();
    let mut l_minus_minus = Vec::new();
    let lambda_f = cover.lambda as f64;
    for (idx, group) in row.outflows.iter().enumerate() {
        if cover.c_minus.contains(&idx) {
            continue;
        }
        let to_l_minus = match group.from_l0_star {
            Some(from_l0_star) => {
                group.capacity > cover.lambda && from_l0_star > lambda_f * group.y_star
            }
            None => group.capacity > cover.lambda,
        };
        if to_l_minus {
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

    let mut recorder = None;
    let lifting = if env.is_certified_vipr() {
        // Without a capacity above the excess the cover follows from the row alone.
        let unit = capacities.into_iter().max()?;
        let rounding = split::Rounding::new(unit, cover.lambda)?;
        recorder = Some(split::Recorder::new(rounding, base, row)?);
        Lifting::Rounding(rounding)
    } else {
        Lifting::Superadditive(SuperadditiveLifting::new(capacities, cover.lambda)?)
    };
    let mut literal_terms: Vec<(structure::BinaryLiteral, i128)> = Vec::new();
    let mut raw_terms: Vec<(column::Id, i128)> = Vec::new();
    let mut upper = row.rhs;
    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        upper = upper.checked_add(group.capacity)?;
    }

    for (idx, group) in row.inflows.iter().enumerate() {
        if cover.c_plus.contains(&idx) {
            if let Some(rec) = recorder.as_mut() {
                rec.cover(group)?;
            }
            upper = upper
                .checked_sub(group.offset_gap)?
                .checked_add(group.u0_shift)?;
            push_group_terms(group, 1, &mut raw_terms, &mut literal_terms)?;
            if group.capacity > cover.lambda {
                let bonus = group.capacity.checked_sub(cover.lambda)?;
                literal_terms.push((group.literal, bonus.checked_neg()?));
                upper = upper.checked_sub(bonus)?;
            }
        } else {
            let lifted = lifting.phi(group.capacity)?;
            let alpha = group.capacity.checked_sub(lifted)?;
            let lift_vub_val = group.from_u0_star - (alpha as f64) * group.y_star;
            let vlb_phi = if group.vlb_jump > 0 {
                lifting.phi(group.vlb_jump)?
            } else {
                0
            };
            let lift_vlb_val = (vlb_phi as f64) * group.y_star;
            if lift_vub_val > frac_tol && lift_vub_val >= lift_vlb_val {
                if let Some(rec) = recorder.as_mut() {
                    rec.lift_flow(group)?;
                }
                upper = upper.checked_add(group.u0_shift)?;
                push_group_terms(group, 1, &mut raw_terms, &mut literal_terms)?;
                if alpha != 0 {
                    literal_terms.push((group.literal, alpha.checked_neg()?));
                }
            } else if vlb_phi > 0 && lift_vlb_val > frac_tol {
                if let Some(rec) = recorder.as_mut() {
                    rec.lift_floor(group)?;
                }
                literal_terms.push((group.literal, vlb_phi));
            } else if let Some(rec) = recorder.as_mut() {
                rec.drop_inflow(group)?;
            }
        }
    }

    let mut col_premises = row.col_premises.clone();
    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        let lifted = lifting.phi(group.capacity)?;
        if lifted > 0 {
            if let (Some(l0_shift), Some(from_l0_star)) = (group.l0_shift, group.from_l0_star)
                && (lifted as f64) * group.y_star > from_l0_star + frac_tol
            {
                if let Some(rec) = recorder.as_mut() {
                    rec.keep_full(group)?;
                }
                push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
                upper = upper.checked_sub(l0_shift)?;
                col_premises.extend(group.lower_premises.iter().copied());
            } else {
                if let Some(rec) = recorder.as_mut() {
                    rec.close_full(group)?;
                }
                literal_terms.push((group.literal, lifted.checked_neg()?));
            }
            upper = upper.checked_sub(lifted)?;
        } else if let Some(rec) = recorder.as_mut() {
            rec.close_full(group)?;
        }
    }

    for &idx in &l_minus {
        let group = row.outflows.get(idx)?;
        if let Some(rec) = recorder.as_mut() {
            rec.open(group, 1)?;
        }
        literal_terms.push((group.literal, cover.lambda.checked_neg()?));
    }

    for &idx in &l_minus_minus {
        let group = row.outflows.get(idx)?;
        if let Some(l0_shift) = group.l0_shift {
            push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
            upper = upper.checked_sub(l0_shift)?;
            col_premises.extend(group.lower_premises.iter().copied());
        } else {
            if let Some(rec) = recorder.as_mut() {
                rec.open(group, 0)?;
            }
            literal_terms.push((group.literal, group.capacity.checked_neg()?));
        }
    }

    for &slack in &row.slacks {
        match slack {
            flow_extract::SlackKind::LowerBound {
                column,
                magnitude,
                lower,
            } => {
                raw_terms.push((column, magnitude.checked_neg()?));
                upper = upper.checked_sub(magnitude.checked_mul(i128::from(lower))?)?;
                col_premises.push((
                    cut_proof::ColumnPremise::new(column, domain::Side::Lower, lower),
                    magnitude,
                ));
            }
            flow_extract::SlackKind::VlbResidual {
                column,
                magnitude,
                literal,
                l0,
                l_jump,
            } => {
                raw_terms.push((column, magnitude.checked_neg()?));
                upper = upper.checked_sub(l0)?;
                literal_terms.push((literal, l_jump));
            }
        }
    }

    for (lit, coeff) in literal_terms {
        if coeff == 0 {
            continue;
        }
        let (term, constant) = separate::literal_restore(lit, coeff)?;
        upper = upper.checked_sub(constant)?;
        let abs_coeff = coeff.abs();
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        if is_neg {
            col_premises.push((
                cut_proof::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                abs_coeff,
            ));
        }
        separate::push_local_binary_premises(
            env.model.problem,
            lit.column,
            is_neg,
            abs_coeff,
            &mut col_premises,
        );
        raw_terms.push(term);
    }

    let deriv = exact::Derivation::raw_exact(raw_terms, upper)?;
    if let Some(rec) = recorder
        && let Some(found) = prove_cover(env, row.validity, &deriv, rec, work)
    {
        let dyn_ok = found.dynamism().is_some_and(|d| d <= max_dyn);
        return (dyn_ok && env.relaxation.is_separated_by(&found, min_eff)).then_some(found);
    }
    let proof = cut_proof::CutProof::combined(
        env.scope.guard(row.validity),
        cut_proof::CombinedProof::new(
            row.row_premises.clone(),
            col_premises,
            1,
            cut_proof::RoundMode::Exact,
        ),
    );
    let cut = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Flow,
        env,
        separate::BaseSlices::default(),
        proof,
    )?;
    let dyn_ok = cut.dynamism().is_some_and(|d| d <= max_dyn);

    (dyn_ok && env.relaxation.is_separated_by(&cut, min_eff)).then_some(cut)
}

// Certified form of a flow cover. A linear combination of rows never cuts off the relaxation point,
// so the certificate has to be a split.
fn prove_cover(
    env: &separate::SeparationEnv<'_>,
    scope: validity::Validity,
    deriv: &exact::Derivation,
    recorder: split::Recorder,
    work: &mut u64,
) -> Option<cut::Cut> {
    let reduced = exact::Derivation::new(deriv.terms().collect(), deriv.upper())?;
    let (whole, part) = deriv.terms().zip(reduced.terms()).next()?;
    let scale = whole.1.checked_div(part.1)?;
    let proof = recorder.prove(env, scope, &reduced, scale, work)?;

    separate::finalize_cut_with_fallback(
        &reduced,
        cut::SeparatorSlot::Flow,
        env,
        separate::BaseSlices::default(),
        cut_proof::CutProof::split(env.scope.guard(scope), proof),
    )
}

fn push_group_terms(
    group: &flow_extract::FlowGroup<'_>,
    sign: i128,
    raw_terms: &mut Vec<(column::Id, i128)>,
    literal_terms: &mut Vec<(structure::BinaryLiteral, i128)>,
) -> Option<()> {
    for &(col, mag) in &group.terms {
        let coeff = mag.checked_mul(sign)?;
        if col == group.literal.column {
            literal_terms.push((group.literal, coeff));
        } else {
            raw_terms.push((col, coeff));
        }
    }

    Some(())
}

fn build_cover(
    row: &flow_extract::RelaxedFlowRow<'_>,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<FlowCover> {
    let mut items: Vec<Candidate> = row
        .inflows
        .iter()
        .enumerate()
        .map(|(index, group)| {
            let cap_f = group.capacity as f64;
            let weight_f = group
                .capacity
                .checked_add(group.offset_gap)
                .unwrap_or(group.capacity) as f64;
            let y = group.y_star.clamp(0.0, 1.0);
            let cost = match seed {
                CoverSeed::Fraction => 1.0 - y,
                CoverSeed::Violation => {
                    let from_lo = group.from_l0_star.unwrap_or(group.from_u0_star);
                    let w_frac = (from_lo / weight_f).clamp(0.0, 1.0);
                    let vub_slack = (cap_f * y - group.from_u0_star).max(0.0) / cap_f;
                    (1.0 - w_frac) + vub_slack
                }
            };
            let cover_weight = group.capacity.saturating_add(group.offset_gap);
            Candidate {
                side: ItemSide::Inflow,
                index,
                literal: group.literal,
                cover_weight,
                cost,
                ratio: cost / (cover_weight as f64),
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
                CoverSeed::Violation => (group.from_u0_star / cap_f).clamp(0.0, 1.0),
            };
            items.push(Candidate {
                side: ItemSide::Outflow,
                index,
                literal: group.literal,
                cover_weight: group.capacity,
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
            .then_with(|| r.cover_weight.cmp(&l.cover_weight))
            .then_with(|| side_rank(l.side).cmp(&side_rank(r.side)))
            .then_with(|| l.literal.cmp(&r.literal))
    });

    let mut selected = Vec::new();
    let mut weight = 0_i128;
    for item in &items {
        if weight > target {
            break;
        }
        weight = weight.checked_add(item.cover_weight)?;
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
        weight = weight.checked_add(best_inflow.cover_weight)?;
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
            .then_with(|| r.cover_weight.cmp(&l.cover_weight))
            .then_with(|| side_rank(r.side).cmp(&side_rank(l.side)))
            .then_with(|| l.literal.cmp(&r.literal))
    });
    let mut kept = Vec::with_capacity(selected.len());
    for item in selected {
        let removable = item.side == ItemSide::Outflow || inflow_count > 1;
        if removable && lambda > item.cover_weight {
            lambda = lambda.checked_sub(item.cover_weight)?;
            if item.side == ItemSide::Inflow {
                inflow_count = inflow_count.saturating_sub(1);
            }
        } else {
            kept.push(item);
        }
    }

    kept.sort_by(|l, r| {
        r.cover_weight
            .cmp(&l.cover_weight)
            .then_with(|| r.cost.total_cmp(&l.cost))
            .then_with(|| l.literal.cmp(&r.literal))
    });
    let mut final_kept = Vec::with_capacity(kept.len());
    for item in kept {
        let removable = item.side == ItemSide::Outflow || inflow_count > 1;
        if removable && lambda > item.cover_weight {
            lambda = lambda.checked_sub(item.cover_weight)?;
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

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};

    use crate::env as separate;
    use crate::exact;
    use crate::families::flow;
    use crate::settings;

    #[test]
    fn two_var_continuous_flow_constraint_generates_cut_while_self_vub_is_skipped() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let x0 = b.add_continuous(0, 10).expect("x0");
        let x1 = b.add_continuous(0, 10).expect("x1");
        // Self-VUB rows: x0 <= 4*y0, x1 <= 4*y1 (len == 2, skipped by flow separator itself)
        b.add_linear_domain(
            vec![(x0, 1), (y0, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub0");
        b.add_linear_domain(
            vec![(x1, 1), (y1, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("vub1");
        // Two-arc continuous flow capacity: x0 + x1 <= 5 (len == 2 with both continuous!)
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("cap");
        b.add_level(
            objective::Sense::Minimize,
            [(y0, 1), (y1, 1)],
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
        // Fractional point: y0=0.75, y1=0.5, x0=3.0, x1=2.0 violates x0 + x1 <= 3 + y0 + y1 (5 > 4.25).
        let point = vec![0.75_f64, 0.5_f64, 3.0_f64, 2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cfg = settings::CutSettings::default();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None));

        let res = flow::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            !res.cuts.is_empty(),
            "2-arc continuous flow constraint x0+x1<=5 must emit lifted flow cover cut"
        );
    }

    fn verify_exact_feasibility_over_grid(
        prob: &milp_core::problem::Problem,
        cut_obj: &milp_model::kernel::cut::Cut,
        bounds: &[(i64, i64)],
    ) -> usize {
        fn rec(
            idx: usize,
            bounds: &[(i64, i64)],
            cur: &mut Vec<i64>,
            prob: &milp_core::problem::Problem,
            cut_obj: &milp_model::kernel::cut::Cut,
            checked: &mut usize,
        ) {
            if let Some(&(lo, hi)) = bounds.get(idx) {
                for v in lo..=hi {
                    cur.push(v);
                    rec(idx + 1, bounds, cur, prob, cut_obj, checked);
                    cur.pop();
                }
                return;
            }
            let feasible = prob.constraints().iter().all(|(_, con)| {
                let Some(lin) = con.as_linear() else {
                    return true;
                };
                let lhs: i128 = lin
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| {
                        let val = cur.get(col.slot()).copied().unwrap_or(0);
                        i128::from(coeff) * i128::from(val)
                    })
                    .sum();
                lin.range().contains(lhs)
            });
            if feasible {
                *checked += 1;
                let pt_i128: Vec<i128> = cur.iter().copied().map(i128::from).collect();
                assert!(
                    cut_obj.satisfies_exact(&pt_i128),
                    "flow cut {:?} <= {} violated feasible point {cur:?}",
                    cut_obj.terms(),
                    cut_obj.upper()
                );
            }
        }

        let mut cur = Vec::with_capacity(bounds.len());
        let mut checked = 0_usize;
        rec(0, bounds, &mut cur, prob, cut_obj, &mut checked);
        assert!(checked > 0);
        checked
    }

    #[test]
    fn lifted_vub_handles_nonzero_offset_gap_across_scales() {
        use milp_model::kernel::cut_proof;
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));

        // Parametric across positive offset_gap values (u0 - l0 = 1, 2, 3) and lower shift l0 = 0, 1.
        for (l0, u0) in [
            (0_i64, 1_i64),
            (0_i64, 2_i64),
            (1_i64, 3_i64),
            (1_i64, 4_i64),
        ] {
            let cap_c = 4_i64;
            let u1 = u0 + cap_c;
            let rhs = 6_i64 + l0;

            let mut b = builder::Builder::new();
            let y0 = b.add_binary().expect("y0");
            let y1 = b.add_binary().expect("y1");
            let y2 = b.add_binary().expect("y2");
            let x0 = b.add_integer(0, 4).expect("x0");
            let x1 = b.add_integer(0, 4).expect("x1");
            let x2 = b.add_integer(l0, u1).expect("x2");

            // Base flow row: x0 + x1 + x2 <= 6 + l0 (after shifting l0, cover rhs = 6, lambda = 8 - 6 = 2).
            let c_base = b
                .add_linear_domain(
                    vec![(x0, 1), (x1, 1), (x2, 1)],
                    domain::Range::AtMost(rhs),
                    tag(0),
                )
                .expect("base");
            let c_vub0 = b
                .add_linear_domain(vec![(x0, 1), (y0, -4)], domain::Range::AtMost(0), tag(1))
                .expect("vub0");
            let c_vub1 = b
                .add_linear_domain(vec![(x1, 1), (y1, -4)], domain::Range::AtMost(0), tag(2))
                .expect("vub1");
            let c_vub2 = b
                .add_linear_domain(
                    vec![(x2, 1), (y2, -cap_c)],
                    domain::Range::AtMost(u0),
                    tag(3),
                )
                .expect("vub2");
            b.add_level(
                objective::Sense::Minimize,
                [(y0, 1), (y1, 1), (y2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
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

            // LP point: y0=0.5, y1=0.5, y2=0.25, x0=2, x1=2, x2=u0+1 (total = 5 + u0 <= 6 + l0 only
            // when u0-l0=1; for larger offset_gap, scale x0,x1 down to 4+l0-u0? Wait: x0=2, x1=2-(u0-l0-1)
            // keeps x2=u0+1 feasible in base row while lift_vub_val = (u0+1 - u0) - 2*0.25 = 0.5 > 0!).
            let slack_gap = (u0 - l0 - 1) as f64;
            let x1_val = (2.0_f64 - slack_gap).max(0.0);
            let y1_val = (x1_val / 4.0).max(0.25);
            let x0_val = (4.0_f64 + (l0 as f64) - (u0 as f64) - x1_val + 1.0).max(0.0);
            let y0_val = (x0_val / 4.0).max(0.25);
            let point = vec![y0_val, y1_val, 0.25_f64, x0_val, x1_val, (u0 as f64) + 1.0];
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let mut env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                10_000,
                None,
            ));

            let res = flow::separate(&env, separate::BaseSlices::new(&bases));
            assert!(res.work > 0, "flow separation must charge DetClock work");
            let res_repeat = flow::separate(&env, separate::BaseSlices::new(&bases));
            assert_eq!(res, res_repeat, "flow separation must be deterministic");

            // At least when u0 - l0 == 1 (x0=2, x1=2, x2=u0+1), the lifted cut x0+x1+x2-2y0-2y1-2y2 <= 3+u0
            // is violated by 0.5 at the fractional point.
            if u0 - l0 == 1 {
                assert!(
                    !res.cuts.is_empty(),
                    "offset_gap={} must emit lifted flow cover cut",
                    u0 - l0
                );
                let has_x2_lifted = res.cuts.iter().any(|c| {
                    c.terms()
                        .iter()
                        .any(|&(col, coeff)| col == x2 && coeff != 0)
                });
                assert!(
                    has_x2_lifted,
                    "lifted cut must include non-cover inflow column x2 when offset_gap > 0"
                );
            }

            for cut_obj in &res.cuts {
                assert!(cut_obj.efficacy(&point) > 0.0);
                verify_exact_feasibility_over_grid(
                    &prob,
                    cut_obj,
                    &[(0, 1), (0, 1), (0, 1), (0, 4), (0, 4), (l0, u1)],
                );
                match &cut_obj.proof().evidence {
                    cut_proof::ProofEvidence::Combined(comb) => {
                        assert_eq!(comb.divisor, 1);
                        assert_eq!(comb.round, cut_proof::RoundMode::Exact);
                        assert!(comb.rows.iter().any(|(rp, w)| matches!(
                            rp,
                            cut_proof::RowPremise::Problem { constraint, .. } if *constraint == c_base
                        ) && *w == 1));
                        assert!(comb.rows.iter().any(|(rp, w)| matches!(
                            rp,
                            cut_proof::RowPremise::Problem { constraint, .. } if *constraint == c_vub0
                        ) && *w == 1));
                        assert!(comb.rows.iter().any(|(rp, w)| matches!(
                            rp,
                            cut_proof::RowPremise::Problem { constraint, .. } if *constraint == c_vub1
                        ) && *w == 1));
                        assert!(comb.rows.iter().any(|(rp, w)| matches!(
                            rp,
                            cut_proof::RowPremise::Problem { constraint, .. } if *constraint == c_vub2
                        ) && *w == 1));
                        if l0 > 0 {
                            assert!(comb.columns.iter().any(|(cp, w)| {
                                cp.column == x2
                                    && cp.side == domain::Side::Lower
                                    && cp.value == l0
                                    && *w == 1
                            }));
                        }
                    }
                    other => panic!("expected Combined Exact proof, got {other:?}"),
                }
                let meta = cut_obj.vipr_metadata();
                assert!(matches!(
                    meta.kind,
                    cut_proof::ViprDerivationKind::LinearOrRounded {
                        rounded: false,
                        divisor: 1,
                        ..
                    }
                ));
            }

            // Also verify budget exhaustion halts deterministically and accounts partial work.
            env.control.budget = 1;
            let budgeted = flow::separate(&env, separate::BaseSlices::new(&bases));
            assert!(budgeted.work >= 1);
        }
    }

    #[test]
    fn lifted_vub_with_offset_gap_zero_polarity_and_outflow_is_exact() {
        use milp_model::kernel::cut_proof;
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));

        // Zero-polarity VUB on lifted inflow x2: x2 <= 5 - 4*b2  <=>  x2 <= 1 + 4*(1 - b2),
        // with x2 >= 0 (offset_gap = 1), plus outflow x3 <= 2*y3.
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let b2 = b.add_binary().expect("b2");
        let y3 = b.add_binary().expect("y3");
        let x0 = b.add_integer(0, 4).expect("x0");
        let x1 = b.add_integer(0, 4).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        let x3 = b.add_integer(0, 2).expect("x3");

        // Base row: x0 + x1 + x2 - x3 <= 4
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, -1)],
            domain::Range::AtMost(4),
            tag(0),
        )
        .expect("base");
        b.add_linear_domain(vec![(x0, 1), (y0, -4)], domain::Range::AtMost(0), tag(1))
            .expect("vub0");
        b.add_linear_domain(vec![(x1, 1), (y1, -4)], domain::Range::AtMost(0), tag(2))
            .expect("vub1");
        // x2 + 4*b2 <= 5 => x2 <= 1 + 4*(1 - b2) with offset_gap = 1
        let c_vub2 = b
            .add_linear_domain(vec![(x2, 1), (b2, 4)], domain::Range::AtMost(5), tag(3))
            .expect("vub2");
        b.add_linear_domain(vec![(x3, 1), (y3, -2)], domain::Range::AtMost(0), tag(4))
            .expect("vub3");
        b.add_level(
            objective::Sense::Minimize,
            [(y0, 1), (y1, 1), (b2, -1), (y3, 1)],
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
        // Fractional point: y0=0.5, y1=0.5, b2=0.75 (lit 1-b2=0.25), y3=1.0,
        // x0=2, x1=2, x2=2 (from_u0=1, lift_vub=1 - 2*0.25 = 0.5), x3=2 (total LHS = 2+2+2-2 = 4).
        let point = vec![0.5_f64, 0.5, 0.75, 1.0, 2.0, 2.0, 2.0, 2.0];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            10_000,
            None,
        ));

        let res = flow::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            !res.cuts.is_empty(),
            "zero-polarity offset_gap > 0 VUB with outflow must emit violated flow cut"
        );
        for cut_obj in &res.cuts {
            assert!(cut_obj.efficacy(&point) > 0.0);
            verify_exact_feasibility_over_grid(
                &prob,
                cut_obj,
                &[
                    (0, 1),
                    (0, 1),
                    (0, 1),
                    (0, 1),
                    (0, 4),
                    (0, 4),
                    (0, 5),
                    (0, 2),
                ],
            );
            if let cut_proof::ProofEvidence::Combined(comb) = &cut_obj.proof().evidence {
                assert_eq!(comb.round, cut_proof::RoundMode::Exact);
                assert!(comb.rows.iter().any(|(rp, _)| matches!(
                    rp,
                    cut_proof::RowPremise::Problem { constraint, .. } if *constraint == c_vub2
                )));
                assert!(comb.columns.iter().any(|(cp, _)| {
                    cp.column == b2 && cp.side == domain::Side::Upper && cp.value == 1
                }));
            } else {
                panic!("expected Combined Exact proof");
            }
        }
    }
}
