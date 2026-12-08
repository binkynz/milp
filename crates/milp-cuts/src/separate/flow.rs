//! Lifted simple generalized flow cover inequalities with VUB/VLB and breakpoint adjustment.
//!
//! Supports variable upper and lower bounds from [`milp_lp::structure::Structure`] and 2-variable
//! bases, non-zero variable lower bounds, and non-zero variable-bound offsets via generalized
//! capacity (`m^+`), breakpoint shift (`t`), and lower-bound jump (`l`) decomposition.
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
use milp_lp::structure::{self, graph};

use crate::{cut, exact, separate};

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
    literal: graph::BinaryLiteral,
    cover_weight: i128,
    cost: f64,
    ratio: f64,
}

#[derive(Clone, Copy, Debug)]
struct VarBoundLink {
    literal: graph::BinaryLiteral,
    vub: Option<(i128, i128)>, // (u0, u1) with u1 > u0
    vlb: Option<(i128, i128)>, // (l0, l1) with l1 > l0
    validity: validity::Validity,
}

#[derive(Default)]
struct VarBoundsIndex {
    by_col: BTreeMap<model_col::Id, Vec<VarBoundLink>>,
}

impl VarBoundsIndex {
    fn build(env: &separate::SeparationEnv<'_>, bases: &[separate::BaseInequality]) -> Self {
        let mut raw: BTreeMap<(model_col::Id, graph::BinaryLiteral), VarBoundLink> =
            BTreeMap::new();

        let record_vub =
            |raw: &mut BTreeMap<(model_col::Id, graph::BinaryLiteral), VarBoundLink>,
             col: model_col::Id,
             lit: graph::BinaryLiteral,
             u0: i128,
             u1: i128,
             scope: validity::Validity| {
                if u1 <= u0 || col == lit.column {
                    return;
                }
                let entry = raw.entry((col, lit)).or_insert(VarBoundLink {
                    literal: lit,
                    vub: None,
                    vlb: None,
                    validity: scope,
                });
                if let Some(joined) =
                    separate::join_validity(entry.validity, scope, env.scope.lineage)
                {
                    entry.validity = joined;
                } else {
                    return;
                }
                entry.vub = Some(match entry.vub {
                    Some((prev_0, prev_1)) => (prev_0.min(u0), prev_1.min(u1)),
                    None => (u0, u1),
                });
            };

        let record_vlb =
            |raw: &mut BTreeMap<(model_col::Id, graph::BinaryLiteral), VarBoundLink>,
             col: model_col::Id,
             lit: graph::BinaryLiteral,
             l0: i128,
             l1: i128,
             scope: validity::Validity| {
                if l1 <= l0 || col == lit.column {
                    return;
                }
                let entry = raw.entry((col, lit)).or_insert(VarBoundLink {
                    literal: lit,
                    vub: None,
                    vlb: None,
                    validity: scope,
                });
                if let Some(joined) =
                    separate::join_validity(entry.validity, scope, env.scope.lineage)
                {
                    entry.validity = joined;
                } else {
                    return;
                }
                entry.vlb = Some(match entry.vlb {
                    Some((prev_0, prev_1)) => (prev_0.max(l0), prev_1.max(l1)),
                    None => (l0, l1),
                });
            };

        // 1. Structure VUB entries (`var <= factor * bin + offset`).
        for vub in env.model.structure.vubs.iter() {
            if !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage) {
                continue;
            }
            if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
            {
                continue;
            }
            if vub.factor > 0 {
                if let Some(u1) = vub.offset.checked_add(vub.factor) {
                    let lit =
                        graph::BinaryLiteral::new(vub.binary, graph::LiteralPolarity::Positive);
                    record_vub(&mut raw, vub.variable, lit, vub.offset, u1, vub.validity);
                }
            } else if vub.factor < 0
                && let Some(u0) = vub.offset.checked_add(vub.factor)
            {
                let lit = graph::BinaryLiteral::new(vub.binary, graph::LiteralPolarity::Negative);
                record_vub(&mut raw, vub.variable, lit, u0, vub.offset, vub.validity);
            }
        }

        // 2. Structure binary implications (`bin == 0/1 => var <=/>= val`).
        for rec in env.model.structure.implications.records() {
            if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
                continue;
            }
            if !separate::is_binary_column(
                env.model.problem,
                env.relaxation.col_sides,
                rec.antecedent,
            ) {
                continue;
            }
            for (trigger_one, imp_opt) in [(true, rec.when_one), (false, rec.when_zero)] {
                let Some(imp) = imp_opt else {
                    continue;
                };
                if imp.column == rec.antecedent {
                    continue;
                }
                let Some(sides) = env.relaxation.col_sides.get(imp.column.slot()) else {
                    continue;
                };
                match imp.side {
                    domain::Side::Upper => {
                        if let Some(glob_u) = sides.exact_upper()
                            && imp.value < glob_u
                        {
                            let pol = if trigger_one {
                                graph::LiteralPolarity::Negative
                            } else {
                                graph::LiteralPolarity::Positive
                            };
                            let lit = graph::BinaryLiteral::new(rec.antecedent, pol);
                            record_vub(
                                &mut raw,
                                imp.column,
                                lit,
                                i128::from(imp.value),
                                i128::from(glob_u),
                                rec.validity,
                            );
                        }
                    }
                    domain::Side::Lower => {
                        if let Some(glob_l) = sides.exact_lower()
                            && imp.value > glob_l
                        {
                            let pol = if trigger_one {
                                graph::LiteralPolarity::Positive
                            } else {
                                graph::LiteralPolarity::Negative
                            };
                            let lit = graph::BinaryLiteral::new(rec.antecedent, pol);
                            record_vlb(
                                &mut raw,
                                imp.column,
                                lit,
                                i128::from(glob_l),
                                i128::from(imp.value),
                                rec.validity,
                            );
                        }
                    }
                }
            }
        }

        // 3. Two-variable base rows (`a_x * x + a_b * b <= rhs`) for exact VUBs and VLBs.
        for base in bases {
            if base.derivation.len() != 2 {
                continue;
            }
            let mut it = base.derivation.terms();
            let (Some((c0, a0)), Some((c1, a1))) = (it.next(), it.next()) else {
                continue;
            };
            let b0 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0);
            let b1 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1);
            let pairs = match (b0, b1) {
                (true, false) => [(c0, a0, c1, a1)].into_iter().take(1).collect::<Vec<_>>(),
                (false, true) => [(c1, a1, c0, a0)].into_iter().take(1).collect::<Vec<_>>(),
                (true, true) => vec![(c0, a0, c1, a1), (c1, a1, c0, a0)],
                (false, false) => continue,
            };
            let rhs = base.derivation.upper();
            for (bin, a_bin, var, a_var) in pairs {
                if a_var == 0 || a_bin == 0 {
                    continue;
                }
                if a_var > 0 && rhs % a_var == 0 && a_bin % a_var == 0 {
                    // VUB: x <= (-a_bin / a_var) * b + (rhs / a_var).
                    if let (Some(factor), Some(offset)) = (
                        a_bin.checked_neg().and_then(|n| n.checked_div(a_var)),
                        rhs.checked_div(a_var),
                    ) {
                        if factor > 0
                            && let Some(u1) = offset.checked_add(factor)
                        {
                            let lit =
                                graph::BinaryLiteral::new(bin, graph::LiteralPolarity::Positive);
                            record_vub(&mut raw, var, lit, offset, u1, base.validity);
                        } else if factor < 0
                            && let Some(u0) = offset.checked_add(factor)
                        {
                            let lit =
                                graph::BinaryLiteral::new(bin, graph::LiteralPolarity::Negative);
                            record_vub(&mut raw, var, lit, u0, offset, base.validity);
                        }
                    }
                } else if a_var < 0
                    && let Some(abs_var) = a_var.checked_neg()
                    && rhs % abs_var == 0
                    && a_bin % abs_var == 0
                {
                    // VLB: x >= (a_bin / |a_var|) * b - (rhs / |a_var|).
                    if let (Some(factor), Some(offset)) = (
                        a_bin.checked_div(abs_var),
                        rhs.checked_div(abs_var).and_then(i128::checked_neg),
                    ) {
                        if factor > 0
                            && let Some(l1) = offset.checked_add(factor)
                        {
                            let lit =
                                graph::BinaryLiteral::new(bin, graph::LiteralPolarity::Positive);
                            record_vlb(&mut raw, var, lit, offset, l1, base.validity);
                        } else if factor < 0
                            && let Some(l0) = offset.checked_add(factor)
                        {
                            let lit =
                                graph::BinaryLiteral::new(bin, graph::LiteralPolarity::Negative);
                            record_vlb(&mut raw, var, lit, l0, offset, base.validity);
                        }
                    }
                }
            }
        }

        let mut by_col: BTreeMap<model_col::Id, Vec<VarBoundLink>> = BTreeMap::new();
        for ((col, _), link) in raw {
            by_col.entry(col).or_default().push(link);
        }

        Self { by_col }
    }

    fn links(&self, col: model_col::Id) -> &[VarBoundLink] {
        self.by_col.get(&col).map_or(&[], Vec::as_slice)
    }

    fn is_empty(&self) -> bool {
        self.by_col.is_empty()
    }
}

#[derive(Clone, Debug)]
struct FlowGroup {
    literal: graph::BinaryLiteral,
    terms: Vec<(model_col::Id, i128)>,
    capacity: i128,
    offset_gap: i128,
    vlb_jump: i128,
    u0_shift: i128,
    y_star: f64,
    from_u0_star: f64,
    from_l0_star: f64,
}

#[derive(Clone, Copy, Debug)]
enum SlackKind {
    LowerBound {
        column: model_col::Id,
        magnitude: i128,
        lower: i64,
    },
    VlbResidual {
        column: model_col::Id,
        magnitude: i128,
        literal: graph::BinaryLiteral,
        l0: i128,
        l_jump: i128,
    },
}

struct RelaxedFlowRow {
    inflows: Vec<FlowGroup>,
    outflows: Vec<FlowGroup>,
    slacks: Vec<SlackKind>,
    rhs: i128,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    validity: validity::Validity,
}

impl RelaxedFlowRow {
    fn has_fractional_binary(&self, frac_tol: f64) -> bool {
        self.inflows
            .iter()
            .chain(self.outflows.iter())
            .any(|g| g.y_star > frac_tol && g.y_star < 1.0 - frac_tol)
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
    let bounds_index = VarBoundsIndex::build(env, bases);
    if bounds_index.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let max_base_len = env.control.settings.flow.max_base_len.as_usize();
    let mut work = 0_u64;
    let mut cuts = Vec::new();
    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if base.derivation.len() > max_base_len {
            continue;
        }
        work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        if let Some(cut) = separate_base(env, base, &bounds_index) {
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
    bounds_index: &VarBoundsIndex,
) -> Option<cut::Cut> {
    let row = extract_flow_row(env, base, bounds_index)?;
    let frac_tol = env.control.settings.flow.fractional_tol.approximate();
    if row.inflows.is_empty() || !row.has_fractional_binary(frac_tol) {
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

#[derive(Clone, Copy, Debug)]
struct PendingArc {
    col: model_col::Id,
    mag: i128,
    literal: graph::BinaryLiteral,
    capacity: i128,
    offset_gap: i128,
    vlb_jump: i128,
    u0_shift: i128,
    l0_shift: i128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TermSign {
    Negative,
    Positive,
}

fn extract_flow_row(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bounds_index: &VarBoundsIndex,
) -> Option<RelaxedFlowRow> {
    let shared = count_shared_literals(env, base, bounds_index);
    let mut inflow_arcs: Vec<PendingArc> = Vec::new();
    let mut outflow_arcs: Vec<PendingArc> = Vec::new();
    let mut direct_in: BTreeMap<graph::BinaryLiteral, i128> = BTreeMap::new();
    let mut direct_out: BTreeMap<graph::BinaryLiteral, i128> = BTreeMap::new();
    let mut slacks: Vec<SlackKind> = Vec::new();
    let mut col_premises: Vec<(cut::ColumnPremise, i128)> = Vec::new();
    let mut rhs = base.derivation.upper();
    let mut validity = base.validity;

    for (col, coeff) in base.derivation.terms() {
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
        {
            rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            let side = if coeff > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            col_premises.push((cut::ColumnPremise::new(col, side, lo), coeff.abs()));
            continue;
        }

        let sign = if coeff > 0 {
            TermSign::Positive
        } else {
            TermSign::Negative
        };
        let is_bin = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col);

        if let Some(selected) =
            select_bound_link(env, col, *sides, sign, is_bin, bounds_index, &shared)
            && let Some(joined) =
                separate::join_validity(validity, selected.validity, env.scope.lineage)
        {
            validity = joined;
            if coeff > 0 {
                let mag = coeff;
                if let Some((u0, u1)) = selected.vub {
                    let (l0, l1) = clamped_lower(sides, selected.vlb)?;
                    if u0 >= l0 && u1 >= l1 && u1 > u0 {
                        let l0_w = mag.checked_mul(l0)?;
                        let l1_w = mag.checked_mul(l1)?;
                        let u0_w = mag.checked_mul(u0)?;
                        let u1_w = mag.checked_mul(u1)?;
                        rhs = rhs.checked_sub(l0_w)?;
                        if sides.exact_lower() == Some(i64::try_from(l0).unwrap_or(i64::MIN))
                            && let Some(lo_i64) = sides.exact_lower()
                        {
                            col_premises.push((
                                cut::ColumnPremise::new(col, domain::Side::Lower, lo_i64),
                                mag,
                            ));
                        }
                        inflow_arcs.push(PendingArc {
                            col,
                            mag,
                            literal: selected.literal,
                            capacity: u1_w.checked_sub(u0_w)?,
                            offset_gap: u0_w.checked_sub(l0_w)?,
                            vlb_jump: l1_w.checked_sub(l0_w)?.max(0),
                            u0_shift: u0_w,
                            l0_shift: l0_w,
                        });
                        continue;
                    }
                }
                if let Some((l0, l1)) = selected.vlb {
                    let (eff_l0, eff_l1) = clamp_vlb(sides, l0, l1);
                    if eff_l1 > eff_l0 {
                        let l0_w = mag.checked_mul(eff_l0)?;
                        let jump = mag.checked_mul(eff_l1.checked_sub(eff_l0)?)?;
                        rhs = rhs.checked_sub(l0_w)?;
                        let entry = direct_in.entry(selected.literal).or_insert(0);
                        *entry = entry.checked_add(jump)?;
                        continue;
                    }
                }
            } else {
                let mag = coeff.checked_neg()?;
                if let Some((u0, u1)) = selected.vub {
                    let eff_u0 = sides.exact_upper().map_or(u0, |hi| u0.min(i128::from(hi)));
                    let eff_u1 = sides.exact_upper().map_or(u1, |hi| u1.min(i128::from(hi)));
                    if eff_u1 > eff_u0 {
                        let u0_w = mag.checked_mul(eff_u0)?;
                        let u1_w = mag.checked_mul(eff_u1)?;
                        rhs = rhs.checked_add(u0_w)?;
                        outflow_arcs.push(PendingArc {
                            col,
                            mag,
                            literal: selected.literal,
                            capacity: u1_w.checked_sub(u0_w)?,
                            offset_gap: 0,
                            vlb_jump: 0,
                            u0_shift: u0_w,
                            l0_shift: 0,
                        });
                        continue;
                    }
                }
                if let Some((l0, l1)) = selected.vlb {
                    let (eff_l0, eff_l1) = clamp_vlb(sides, l0, l1);
                    if eff_l1 > eff_l0 {
                        let l0_w = mag.checked_mul(eff_l0)?;
                        let jump = mag.checked_mul(eff_l1.checked_sub(eff_l0)?)?;
                        rhs = rhs.checked_add(l0_w)?;
                        let entry = direct_out.entry(selected.literal).or_insert(0);
                        *entry = entry.checked_add(jump)?;
                        slacks.push(SlackKind::VlbResidual {
                            column: col,
                            magnitude: mag,
                            literal: selected.literal,
                            l0: l0_w,
                            l_jump: jump,
                        });
                        continue;
                    }
                }
            }
        }

        if is_bin {
            let lit = graph::BinaryLiteral::new(col, graph::LiteralPolarity::Positive);
            if coeff > 0 {
                let entry = direct_in.entry(lit).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            } else {
                let entry = direct_out.entry(lit).or_insert(0);
                *entry = entry.checked_add(coeff.checked_neg()?)?;
            }
            continue;
        }

        let lo = sides.exact_lower()?;
        relax_non_vub(
            col,
            coeff,
            lo,
            sides.exact_upper(),
            &mut rhs,
            &mut slacks,
            &mut col_premises,
        )?;
    }

    let inflows = build_groups(env, inflow_arcs, direct_in)?;
    let outflows = build_groups(env, outflow_arcs, direct_out)?;

    Some(RelaxedFlowRow {
        inflows,
        outflows,
        slacks,
        rhs,
        col_premises,
        validity,
    })
}

fn clamped_lower(
    sides: &milp_lp::node::view::BoundSides,
    vlb: Option<(i128, i128)>,
) -> Option<(i128, i128)> {
    match (sides.exact_lower().map(i128::from), vlb) {
        (Some(glob), Some((l0, l1))) => Some((glob.max(l0), glob.max(l1))),
        (Some(glob), None) => Some((glob, glob)),
        (None, Some((l0, l1))) => Some((l0, l1)),
        (None, None) => None,
    }
}

fn clamp_vlb(sides: &milp_lp::node::view::BoundSides, l0: i128, l1: i128) -> (i128, i128) {
    match sides.exact_lower().map(i128::from) {
        Some(glob) => (glob.max(l0), glob.max(l1)),
        None => (l0, l1),
    }
}

fn count_shared_literals(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bounds_index: &VarBoundsIndex,
) -> BTreeMap<(graph::BinaryLiteral, TermSign), usize> {
    let mut counts: BTreeMap<(graph::BinaryLiteral, TermSign), usize> = BTreeMap::new();
    for (col, coeff) in base.derivation.terms() {
        let sign = if coeff > 0 {
            TermSign::Positive
        } else {
            TermSign::Negative
        };
        let mut seen_for_col: BTreeSet<graph::BinaryLiteral> = BTreeSet::new();
        for link in bounds_index.links(col) {
            if structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage)
                && seen_for_col.insert(link.literal)
            {
                *counts.entry((link.literal, sign)).or_insert(0) += 1;
            }
        }
        if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            let lit = graph::BinaryLiteral::new(col, graph::LiteralPolarity::Positive);
            if seen_for_col.insert(lit) {
                *counts.entry((lit, sign)).or_insert(0) += 1;
            }
        }
    }

    counts
}

fn select_bound_link(
    env: &separate::SeparationEnv<'_>,
    col: model_col::Id,
    sides: milp_lp::node::view::BoundSides,
    sign: TermSign,
    is_bin: bool,
    bounds_index: &VarBoundsIndex,
    shared: &BTreeMap<(graph::BinaryLiteral, TermSign), usize>,
) -> Option<VarBoundLink> {
    let x_star = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let mut best: Option<(bool, bool, f64, VarBoundLink)> = None;

    for &link in bounds_index.links(col) {
        if !structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if separate::join_validity(env.scope.validity, link.validity, env.scope.lineage).is_none() {
            continue;
        }
        if is_bin {
            let shared_same = shared.get(&(link.literal, sign)).copied().unwrap_or(0) >= 2;
            if link.literal.column == col || !shared_same {
                continue;
            }
        }
        let usable = match sign {
            TermSign::Positive => {
                if let Some((u0, u1)) = link.vub
                    && let Some((l0, l1)) = clamped_lower(&sides, link.vlb)
                {
                    u0 >= l0 && u1 >= l1 && u1 > u0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1);
                    e1 > e0
                } else {
                    false
                }
            }
            TermSign::Negative => {
                if let Some((u0, u1)) = link.vub {
                    let e0 = sides.exact_upper().map_or(u0, |hi| u0.min(i128::from(hi)));
                    let e1 = sides.exact_upper().map_or(u1, |hi| u1.min(i128::from(hi)));
                    e1 > e0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1);
                    e1 > e0
                } else {
                    false
                }
            }
        };
        if !usable {
            continue;
        }

        let is_shared = shared.get(&(link.literal, sign)).copied().unwrap_or(0) >= 2;
        let has_vub = link.vub.is_some();
        let y_star = separate::literal_value(link.literal, env.relaxation.point);
        let slack = if let Some((u0, u1)) = link.vub {
            ((u0 as f64) + ((u1 - u0) as f64) * y_star - x_star).abs()
        } else if let Some((l0, l1)) = link.vlb {
            (x_star - ((l0 as f64) + ((l1 - l0) as f64) * y_star)).abs()
        } else {
            f64::INFINITY
        };

        let better = best
            .as_ref()
            .is_none_or(|(b_shared, b_vub, b_slack, b_link)| {
                is_shared
                    .cmp(b_shared)
                    .then_with(|| has_vub.cmp(b_vub))
                    .then_with(|| b_slack.total_cmp(&slack))
                    .then_with(|| b_link.literal.cmp(&link.literal))
                    == Ordering::Greater
            });
        if better {
            best = Some((is_shared, has_vub, slack, link));
        }
    }

    best.map(|(_, _, _, link)| link)
}

fn relax_non_vub(
    col: model_col::Id,
    coeff: i128,
    lo: i64,
    hi: Option<i64>,
    rhs: &mut i128,
    slacks: &mut Vec<SlackKind>,
    col_premises: &mut Vec<(cut::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff > 0 {
        *rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
        col_premises.push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
    } else {
        let mag = coeff.checked_neg()?;
        if let Some(upper) = hi {
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(upper))?)?;
            col_premises.push((
                cut::ColumnPremise::new(col, domain::Side::Upper, upper),
                mag,
            ));
        } else {
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(lo))?)?;
            slacks.push(SlackKind::LowerBound {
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
    arcs: Vec<PendingArc>,
    direct: BTreeMap<graph::BinaryLiteral, i128>,
) -> Option<Vec<FlowGroup>> {
    let mut merged: BTreeMap<graph::BinaryLiteral, FlowGroup> = BTreeMap::new();
    for arc in arcs {
        if arc.capacity <= 0 {
            continue;
        }
        let x_star = env
            .relaxation
            .point
            .get(arc.col.slot())
            .copied()
            .unwrap_or(0.0);
        let y_star = separate::literal_value(arc.literal, env.relaxation.point);
        let group = merged.entry(arc.literal).or_insert_with(|| FlowGroup {
            literal: arc.literal,
            terms: Vec::new(),
            capacity: 0,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: 0,
            y_star,
            from_u0_star: 0.0,
            from_l0_star: 0.0,
        });
        group.terms.push((arc.col, arc.mag));
        group.capacity = group.capacity.checked_add(arc.capacity)?;
        group.offset_gap = group.offset_gap.checked_add(arc.offset_gap)?;
        group.vlb_jump = group.vlb_jump.checked_add(arc.vlb_jump)?;
        group.u0_shift = group.u0_shift.checked_add(arc.u0_shift)?;
        group.from_u0_star += (arc.mag as f64) * x_star - (arc.u0_shift as f64);
        group.from_l0_star += (arc.mag as f64) * x_star - (arc.l0_shift as f64);
    }

    for (literal, mag) in direct {
        if mag <= 0 {
            continue;
        }
        let y_star = separate::literal_value(literal, env.relaxation.point);
        let group = merged.entry(literal).or_insert_with(|| FlowGroup {
            literal,
            terms: Vec::new(),
            capacity: 0,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: 0,
            y_star,
            from_u0_star: 0.0,
            from_l0_star: 0.0,
        });
        group.terms.push((literal.column, mag));
        group.capacity = group.capacity.checked_add(mag)?;
        group.vlb_jump = group.vlb_jump.checked_add(mag)?;
        let term_star = (mag as f64) * y_star;
        group.from_u0_star += term_star;
        group.from_l0_star += term_star;
    }

    let mut groups: Vec<FlowGroup> = merged.into_values().filter(|g| g.capacity > 0).collect();
    groups.sort_by_key(|g| g.literal);

    Some(groups)
}

fn separate_cover(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    row: &RelaxedFlowRow,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<cut::Cut> {
    let frac_tol = env.control.settings.flow.fractional_tol.approximate();
    let min_eff = env.control.settings.flow.min_efficacy.approximate();
    let max_dyn = u128::from(env.control.settings.flow.max_dynamism.get());

    let cover = build_cover(row, mode, seed)?;
    let mut l_minus = Vec::new();
    let mut l_minus_minus = Vec::new();
    let lambda_f = cover.lambda as f64;
    for (idx, group) in row.outflows.iter().enumerate() {
        if cover.c_minus.contains(&idx) {
            continue;
        }
        if group.capacity > cover.lambda && group.from_u0_star > lambda_f * group.y_star {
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
    let mut literal_terms: Vec<(graph::BinaryLiteral, i128)> = Vec::new();
    let mut raw_terms: Vec<(model_col::Id, i128)> = Vec::new();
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

    for &idx in &cover.c_minus {
        let group = row.outflows.get(idx)?;
        let lifted = lifting.phi(group.capacity)?;
        if lifted > 0 {
            if (lifted as f64) * group.y_star > group.from_u0_star + frac_tol {
                push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
                upper = upper.checked_sub(group.u0_shift)?;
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
        push_group_terms(group, -1, &mut raw_terms, &mut literal_terms)?;
        upper = upper.checked_sub(group.u0_shift)?;
    }

    let mut col_premises = row.col_premises.clone();
    for &slack in &row.slacks {
        match slack {
            SlackKind::LowerBound {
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
            SlackKind::VlbResidual {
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
        if lit.polarity == graph::LiteralPolarity::Negative {
            col_premises.push((
                cut::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                coeff.abs(),
            ));
        }
        raw_terms.push(term);
    }

    let deriv = exact::Derivation::new(raw_terms, upper)?;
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
    let dyn_ok = cut.dynamism().is_some_and(|d| d <= max_dyn);
    let eff = cut.efficacy(env.relaxation.point);

    (dyn_ok && eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn push_group_terms(
    group: &FlowGroup,
    sign: i128,
    raw_terms: &mut Vec<(model_col::Id, i128)>,
    literal_terms: &mut Vec<(graph::BinaryLiteral, i128)>,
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

fn build_cover(row: &RelaxedFlowRow, mode: CoverMode, seed: CoverSeed) -> Option<FlowCover> {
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
                    let w_frac = (group.from_l0_star / weight_f).clamp(0.0, 1.0);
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
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure::tables;
    use milp_lp::{node, solver, structure};

    use crate::{exact, separate};

    #[test]
    fn flow_separates_nonzero_vub_offset_and_nonzero_lower_and_preserves_feasible_points() {
        // x0 in [1, 10], x1 in [1, 10], x2 in [0, 10]
        // VUBs: x0 <= 7*y0 + 3 (offset=3 > lower=1), x1 <= 7*y1 + 3, x2 <= 8*y2 + 2
        // Row: x0 + x1 + x2 <= 16
        let mut pb = builder::Builder::new();
        let y0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x0 = pb
            .add_column(column::Column::bounded(1, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(1, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x2 = pb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (y0, -7)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x1, 1), (y1, -7)],
            3,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x2, 1), (y2, -8)],
            2,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            16,
            row::Origin::Model(row::Tag::new(3)),
        ))
        .unwrap();
        let obj = pb
            .objective(vec![
                (y0, 10),
                (y1, 10),
                (y2, 10),
                (x0, -3),
                (x1, -3),
                (x2, -2),
            ])
            .unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(pb.build());
        let mut lp = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();

        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x0, y0, 7, 3, prob.validity()));
        stores
            .vubs
            .insert(tables::VubEntry::new(x1, y1, 7, 3, prob.validity()));
        stores
            .vubs
            .insert(tables::VubEntry::new(x2, y2, 8, 2, prob.validity()));

        let col_sides = exact::read_col_bound_sides(&lp);
        let row_sides = exact::read_row_bound_sides(&lp);
        let point = lp.iterate().unwrap().col_values();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = separate::flow::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected flow cut with nonzero offset/lower"
        );

        // Verify all feasible extreme points across y in {0,1}^3.
        let mut feasible = Vec::new();
        for b0 in 0_i128..=1 {
            for b1 in 0_i128..=1 {
                for b2 in 0_i128..=1 {
                    for vx0 in [1_i128, 3 + 7 * b0] {
                        for vx1 in [1_i128, 3 + 7 * b1] {
                            for vx2 in [0_i128, 2 + 8 * b2] {
                                if vx0 <= 3 + 7 * b0
                                    && vx1 <= 3 + 7 * b1
                                    && vx2 <= 2 + 8 * b2
                                    && vx0 + vx1 + vx2 <= 16
                                {
                                    feasible.push(vec![b0, b1, b2, vx0, vx1, vx2]);
                                }
                            }
                        }
                    }
                }
            }
        }
        for c in &res.cuts {
            for pt in &feasible {
                assert!(
                    c.satisfies_exact(pt),
                    "cut {:?} <= {} violated feasible point {pt:?} (lp={point:?})",
                    c.terms(),
                    c.upper()
                );
            }
        }
    }

    #[test]
    fn flow_supports_vlb_on_inflow_and_outflow() {
        // x1 <= 5*y1, x2 <= 5*y2, x3 >= 4*y3 (VLB on outflow!), x1 + x2 - x3 <= 3.
        let mut pb = builder::Builder::new();
        let y1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y2 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y3 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x2 = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x3 = pb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x1, 1), (y1, -5)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x2, 1), (y2, -5)],
            0,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_least(
            vec![(x3, 1), (y3, -4)],
            0,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x1, 1), (x2, 1), (x3, -1)],
            3,
            row::Origin::Model(row::Tag::new(3)),
        ))
        .unwrap();
        let obj = pb
            .objective(vec![
                (y1, 10),
                (y2, 10),
                (y3, -25),
                (x1, -4),
                (x2, -4),
                (x3, 5),
            ])
            .unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(pb.build());
        let mut lp = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();

        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x1, y1, 5, 0, prob.validity()));
        stores
            .vubs
            .insert(tables::VubEntry::new(x2, y2, 5, 0, prob.validity()));

        let col_sides = exact::read_col_bound_sides(&lp);
        let row_sides = exact::read_row_bound_sides(&lp);
        let point = lp.iterate().unwrap().col_values();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = separate::flow::separate(&env, &bases);
        assert!(!res.cuts.is_empty(), "expected VLB flow cut");

        let pts = [
            vec![1, 1, 0, 3, 0, 0],
            vec![1, 1, 1, 5, 2, 4],
            vec![1, 0, 1, 5, 0, 4],
            vec![0, 0, 1, 0, 0, 4],
            vec![1, 1, 1, 5, 5, 7],
        ];
        for c in &res.cuts {
            for pt in &pts {
                assert!(c.satisfies_exact(pt), "cut violated feasible point {pt:?}");
            }
        }
    }
}
