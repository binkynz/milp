//! Lifted simple generalized flow cover inequalities with superadditive lifting.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

pub(super) mod extract;
pub(crate) mod twin;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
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
    let mut cuts = env
        .twins()
        .map_or_else(Vec::new, |twins| twins.separate(env, &mut work));
    let Some(bounds_index) = flow_vub::VarBoundsIndex::build(env, bases, &mut work) else {
        return separate::SeparationResult::cancelled(cuts, work);
    };
    if bounds_index.is_empty() {
        return separate::SeparationResult::completed(cuts, work);
    }

    let max_base_len = env.control.settings.flow.max_base_len.as_usize();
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
    let min_eff = env.control.settings.flow.min_efficacy.approximate();
    let max_dyn = u128::from(env.control.settings.flow.max_dynamism);

    let cover = build_cover(row, mode, seed)?;
    let open = OpenOutflows::split(row, &cover);
    let mut capacities = Vec::new();
    for &idx in &cover.c_plus {
        let group = row.inflows.get(idx)?;
        if group.capacity > cover.lambda {
            capacities.push(group.capacity);
        }
    }
    capacities.extend(open.by_lambda.iter().map(|group| group.capacity));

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
    let mut cut_row = CoverRow {
        lambda: cover.lambda,
        frac_tol: crate::settings::ppm_to_f64(env.control.settings.flow.fractional_tol),
        lifting,
        recorder,
        literal_terms: Vec::new(),
        raw_terms: Vec::new(),
        upper: row.rhs,
        col_premises: row.col_premises.clone(),
    };
    for (idx, group) in row.inflows.iter().enumerate() {
        if cover.c_plus.contains(&idx) {
            cut_row.add_cover_inflow(group)?;
        } else {
            cut_row.lift_inflow(group)?;
        }
    }
    for &idx in &cover.c_minus {
        cut_row.add_full_outflow(row.outflows.get(idx)?)?;
    }
    for group in &open.by_lambda {
        cut_row.record(|rec| rec.open(group, 1))?;
        cut_row
            .literal_terms
            .push((group.literal, cover.lambda.checked_neg()?));
    }
    for group in &open.by_capacity {
        cut_row.add_open_outflow(group)?;
    }
    for &slack in &row.slacks {
        cut_row.restore_slack(slack)?;
    }
    cut_row.restore_literals(env)?;

    let CoverRow {
        recorder,
        raw_terms,
        upper,
        col_premises,
        ..
    } = cut_row;
    let deriv = exact::Derivation::raw_exact(raw_terms, upper)?;
    let is_kept = |found: &cut::Cut| {
        found.dynamism().is_some_and(|d| d <= max_dyn)
            && env.relaxation.is_separated_by(found, min_eff)
    };
    if let Some(rec) = recorder
        && let Some(split) = rec.into_split()
        && let Some(found) = prove_cover(env, row.validity, &deriv, split, work)
    {
        return Some(found).filter(is_kept);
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

    separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Flow,
        env,
        separate::BaseSlices::default(),
        proof,
    )
    .filter(is_kept)
}

/// Outflows the cover does not count at full capacity, by the term that replaces their flow.
struct OpenOutflows<'r, 'a> {
    /// Replaced by the cover excess times their switch.
    by_lambda: Vec<&'r flow_extract::FlowGroup<'a>>,
    /// Kept as flow above their lower bound, or replaced by their capacity times their switch.
    by_capacity: Vec<&'r flow_extract::FlowGroup<'a>>,
}

impl<'r, 'a> OpenOutflows<'r, 'a> {
    fn split(row: &'r flow_extract::RelaxedFlowRow<'a>, cover: &FlowCover) -> Self {
        let lambda = cover.lambda as f64;
        let (by_lambda, by_capacity) = row
            .outflows
            .iter()
            .enumerate()
            .filter(|(idx, _)| !cover.c_minus.contains(idx))
            .map(|(_, group)| group)
            .partition(|group| {
                group.capacity > cover.lambda
                    && group
                        .from_l0_star
                        .is_none_or(|from_l0| from_l0 > lambda * group.y_star)
            });

        Self {
            by_lambda,
            by_capacity,
        }
    }
}

/// Lifted flow cover cut under construction over raw columns and unrestored switch literals.
struct CoverRow {
    lambda: i128,
    frac_tol: f64,
    lifting: Lifting,
    /// Split certificate collected alongside the cut in certified runs.
    recorder: Option<split::Recorder>,
    literal_terms: Vec<(structure::BinaryLiteral, i128)>,
    raw_terms: Vec<(column::Id, i128)>,
    upper: i128,
    col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

impl CoverRow {
    fn record(&mut self, step: impl FnOnce(&mut split::Recorder) -> Option<()>) -> Option<()> {
        match self.recorder.as_mut() {
            Some(rec) => step(rec),
            None => Some(()),
        }
    }

    fn push_flow(&mut self, group: &flow_extract::FlowGroup<'_>, sign: i128) -> Option<()> {
        for &(col, mag) in &group.terms {
            let coeff = mag.checked_mul(sign)?;
            if col == group.literal.column {
                self.literal_terms.push((group.literal, coeff));
            } else {
                self.raw_terms.push((col, coeff));
            }
        }

        Some(())
    }

    /// Restores an outflow as its flow above the lower bound `l0_shift`.
    fn push_outflow(&mut self, group: &flow_extract::FlowGroup<'_>, l0_shift: i128) -> Option<()> {
        self.push_flow(group, -1)?;
        self.upper = self.upper.checked_sub(l0_shift)?;
        self.col_premises
            .extend(group.lower_premises.iter().copied());
        Some(())
    }

    fn add_cover_inflow(&mut self, group: &flow_extract::FlowGroup<'_>) -> Option<()> {
        self.record(|rec| rec.cover(group))?;
        self.upper = self
            .upper
            .checked_sub(group.offset_gap)?
            .checked_add(group.u0_shift)?;
        self.push_flow(group, 1)?;
        if group.capacity > self.lambda {
            let bonus = group.capacity.checked_sub(self.lambda)?;
            self.literal_terms
                .push((group.literal, bonus.checked_neg()?));
            self.upper = self.upper.checked_sub(bonus)?;
        }
        Some(())
    }

    /// Lifts an inflow outside the cover by whichever of its variable bounds is more violated.
    fn lift_inflow(&mut self, group: &flow_extract::FlowGroup<'_>) -> Option<()> {
        let lifted = self.lifting.phi(group.capacity)?;
        let alpha = group.capacity.checked_sub(lifted)?;
        let from_vub = group.from_u0_star - (alpha as f64) * group.y_star;
        let vlb_phi = if group.vlb_jump > 0 {
            self.lifting.phi(group.vlb_jump)?
        } else {
            0
        };
        let from_vlb = (vlb_phi as f64) * group.y_star;
        if from_vub > self.frac_tol && from_vub >= from_vlb {
            self.record(|rec| rec.lift_flow(group))?;
            self.upper = self.upper.checked_add(group.u0_shift)?;
            self.push_flow(group, 1)?;
            if alpha != 0 {
                self.literal_terms
                    .push((group.literal, alpha.checked_neg()?));
            }
        } else if vlb_phi > 0 && from_vlb > self.frac_tol {
            self.record(|rec| rec.lift_floor(group))?;
            self.literal_terms.push((group.literal, vlb_phi));
        } else {
            self.record(|rec| rec.drop_inflow(group))?;
        }
        Some(())
    }

    /// Adds an outflow that the cover counts at full capacity.
    fn add_full_outflow(&mut self, group: &flow_extract::FlowGroup<'_>) -> Option<()> {
        self.upper = self.upper.checked_add(group.capacity)?;
        let lifted = self.lifting.phi(group.capacity)?;
        if lifted <= 0 {
            return self.record(|rec| rec.close_full(group));
        }
        if let (Some(l0_shift), Some(from_l0_star)) = (group.l0_shift, group.from_l0_star)
            && (lifted as f64) * group.y_star > from_l0_star + self.frac_tol
        {
            self.record(|rec| rec.keep_full(group))?;
            self.push_outflow(group, l0_shift)?;
        } else {
            self.record(|rec| rec.close_full(group))?;
            self.literal_terms
                .push((group.literal, lifted.checked_neg()?));
        }
        self.upper = self.upper.checked_sub(lifted)?;
        Some(())
    }

    fn add_open_outflow(&mut self, group: &flow_extract::FlowGroup<'_>) -> Option<()> {
        if let Some(l0_shift) = group.l0_shift {
            return self.push_outflow(group, l0_shift);
        }
        self.record(|rec| rec.open(group, 0))?;
        self.literal_terms
            .push((group.literal, group.capacity.checked_neg()?));
        Some(())
    }

    fn restore_slack(&mut self, slack: flow_extract::SlackKind) -> Option<()> {
        match slack {
            flow_extract::SlackKind::LowerBound {
                column,
                magnitude,
                lower,
            } => {
                self.raw_terms.push((column, magnitude.checked_neg()?));
                self.upper = self
                    .upper
                    .checked_sub(magnitude.checked_mul(i128::from(lower))?)?;
                self.col_premises.push((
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
                self.raw_terms.push((column, magnitude.checked_neg()?));
                self.upper = self.upper.checked_sub(l0)?;
                self.literal_terms.push((literal, l_jump));
            }
        }
        Some(())
    }

    /// Rewrites the collected switch literals over their raw binaries.
    fn restore_literals(&mut self, env: &separate::SeparationEnv<'_>) -> Option<()> {
        for &(lit, coeff) in self.literal_terms.iter().filter(|(_, coeff)| *coeff != 0) {
            let (term, constant) = separate::literal_restore(lit, coeff)?;
            self.upper = self.upper.checked_sub(constant)?;
            let abs_coeff = coeff.abs();
            let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
            if is_neg {
                self.col_premises.push((
                    cut_proof::ColumnPremise::new(lit.column, domain::Side::Upper, 1),
                    abs_coeff,
                ));
            }
            separate::push_local_binary_premises(
                env.model.problem,
                lit.column,
                is_neg,
                abs_coeff,
                &mut self.col_premises,
            );
            self.raw_terms.push(term);
        }
        Some(())
    }
}

// Certified form of a flow cover. A linear combination of rows never cuts off the relaxation point,
// so the certificate has to be a split.
fn prove_cover(
    env: &separate::SeparationEnv<'_>,
    scope: validity::Validity,
    deriv: &exact::Derivation,
    split: split::Split,
    work: &mut u64,
) -> Option<cut::Cut> {
    let reduced = exact::Derivation::new(deriv.terms().collect(), deriv.upper())?;
    let (whole, part) = deriv.terms().zip(reduced.terms()).next()?;
    let scale = whole.1.checked_div(part.1)?;
    let proof = split.prove(env, scope, &reduced, scale, work)?;

    separate::finalize_cut_with_fallback(
        &reduced,
        cut::SeparatorSlot::Flow,
        env,
        separate::BaseSlices::default(),
        cut_proof::CutProof::split(env.scope.guard(scope), proof),
    )
}

fn build_cover(
    row: &flow_extract::RelaxedFlowRow<'_>,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<FlowCover> {
    let (mut items, target) = cover_candidates(row, mode, seed)?;
    items.sort_by(|l, r| {
        l.ratio
            .total_cmp(&r.ratio)
            .then_with(|| r.cover_weight.cmp(&l.cover_weight))
            .then_with(|| l.side.cmp(&r.side))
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
    selected.sort_by(|l, r| {
        r.cost
            .total_cmp(&l.cost)
            .then_with(|| r.cover_weight.cmp(&l.cover_weight))
            .then_with(|| r.side.cmp(&l.side))
            .then_with(|| l.literal.cmp(&r.literal))
    });
    drop_redundant(&mut selected, &mut lambda);
    selected.sort_by(|l, r| {
        r.cover_weight
            .cmp(&l.cover_weight)
            .then_with(|| r.cost.total_cmp(&l.cost))
            .then_with(|| l.literal.cmp(&r.literal))
    });
    drop_redundant(&mut selected, &mut lambda);
    if lambda <= 0 {
        return None;
    }

    let indices = |side: ItemSide| -> BTreeSet<usize> {
        selected
            .iter()
            .filter(|item| item.side == side)
            .map(|item| item.index)
            .collect()
    };
    let c_minus: BTreeSet<usize> = match mode {
        CoverMode::Joint => {
            let excluded = indices(ItemSide::Outflow);
            (0..row.outflows.len())
                .filter(|idx| !excluded.contains(idx))
                .collect()
        }
        CoverMode::InflowOnly => BTreeSet::new(),
    };

    Some(FlowCover {
        c_plus: indices(ItemSide::Inflow),
        c_minus,
        lambda,
    })
}

/// Removes items in order while the cover stays above its target and keeps at least one inflow.
fn drop_redundant(items: &mut Vec<Candidate>, lambda: &mut i128) {
    let mut inflow_count = items
        .iter()
        .filter(|item| item.side == ItemSide::Inflow)
        .count();
    items.retain(|item| {
        let removable = item.side == ItemSide::Outflow || inflow_count > 1;
        if !removable || *lambda <= item.cover_weight {
            return true;
        }
        *lambda = lambda.saturating_sub(item.cover_weight);
        if item.side == ItemSide::Inflow {
            inflow_count = inflow_count.saturating_sub(1);
        }
        false
    });
}

/// Cover items of `row` with the weight that a cover has to exceed.
///
/// In [`CoverMode::Joint`] every outflow counts at full capacity unless its item is selected.
fn cover_candidates(
    row: &flow_extract::RelaxedFlowRow<'_>,
    mode: CoverMode,
    seed: CoverSeed,
) -> Option<(Vec<Candidate>, i128)> {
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

    Some((items, target))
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
