//! Lifted simple generalized flow cover inequalities with superadditive lifting.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::problem::column;

use crate::cuts::{cut, exact, flow_extract, flow_vub, separate};
use crate::kernel::structure;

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

/// Separates lifted simple generalized flow cover cuts over bases carrying variable upper or
/// lower bounds.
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
        if let Some(cut) = separate_base(env, base, &bounds_index, &mut shared) {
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
) -> Option<cut::Cut> {
    let row = flow_extract::extract_flow_row(env, base, bounds_index, shared)?;
    let frac_tol = env.control.settings.flow.fractional_tol.approximate();
    if row.inflows.is_empty() || !row.has_fractional_binary(frac_tol) {
        return None;
    }

    let mut best: Option<(cut::Cut, f64)> = None;
    for seed in [CoverSeed::Fraction, CoverSeed::Violation] {
        let joint = separate_cover(env, &row, CoverMode::Joint, seed);
        let pure_inflow = if row.rhs > 0 && !row.outflows.is_empty() {
            separate_cover(env, &row, CoverMode::InflowOnly, seed)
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
    row: &flow_extract::RelaxedFlowRow,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<cut::Cut> {
    let frac_tol = env.control.settings.flow.fractional_tol.approximate();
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

    let lifting = SuperadditiveLifting::new(capacities, cover.lambda)?;
    let mut literal_terms: Vec<(structure::BinaryLiteral, i128)> = Vec::new();
    let mut raw_terms: Vec<(column::Id, i128)> = Vec::new();
    let mut upper = row.rhs;
    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        upper = upper.checked_add(group.capacity)?;
    }

    for (idx, group) in row.inflows.iter().enumerate() {
        if cover.c_plus.contains(&idx) {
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
            if group.offset_gap == 0 && lift_vub_val > frac_tol && lift_vub_val >= lift_vlb_val {
                upper = upper.checked_add(group.u0_shift)?;
                push_group_terms(group, 1, &mut raw_terms, &mut literal_terms)?;
                if alpha != 0 {
                    literal_terms.push((group.literal, alpha.checked_neg()?));
                }
            } else if vlb_phi > 0 && lift_vlb_val > frac_tol {
                literal_terms.push((group.literal, vlb_phi));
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
                push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
                upper = upper.checked_sub(l0_shift)?;
                col_premises.extend(group.lower_premises.iter().copied());
            } else {
                literal_terms.push((group.literal, lifted.checked_neg()?));
            }
            upper = upper.checked_sub(lifted)?;
        }
    }

    for &idx in &l_minus {
        let group = row.outflows.get(idx)?;
        literal_terms.push((group.literal, cover.lambda.checked_neg()?));
    }

    for &idx in &l_minus_minus {
        let group = row.outflows.get(idx)?;
        if let Some(l0_shift) = group.l0_shift {
            push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
            upper = upper.checked_sub(l0_shift)?;
            col_premises.extend(group.lower_premises.iter().copied());
        } else {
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
                    cut::ColumnPremise::new(column, domain::Side::Lower, lower),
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
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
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

    let deriv = exact::Derivation::new(raw_terms, upper)?;
    let proof = cut::CutProof::combined(
        row.validity,
        cut::CombinedProof::new(
            row.row_premises.clone(),
            col_premises,
            1,
            cut::RoundMode::Exact,
        ),
    );
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Flow, env, &[], proof)?;
    let dyn_ok = cut.dynamism().is_some_and(|d| d <= max_dyn);
    let eff = cut.efficacy(env.relaxation.point);

    (dyn_ok && eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn push_group_terms(
    group: &flow_extract::FlowGroup,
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
    row: &flow_extract::RelaxedFlowRow,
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

    use crate::cuts::{exact, flow, separate, settings};
    use crate::kernel::{model, structure};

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

        let res = flow::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "2-arc continuous flow constraint x0+x1<=5 must emit lifted flow cover cut"
        );
    }
}
